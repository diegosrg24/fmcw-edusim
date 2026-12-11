"""A1b_view - the view layer of scopes 4-6 driven IN-PROCESS (real ipywidgets objects, manual debouncer): wiring of every control to its LabState field, the status / stale / refusal behaviour,
the derived-quantity and validity tables against the compute layer, the display options, the target editor, the oscilloscope feed. The same panels are driven through a REAL kernel in
test_lab_view_b_kernel*.py and a REAL browser in test_lab_view_b_browser.py. SYNTHETIC; every number is an example.

Oracles are INDEPENDENT of lab_view_b: lab_core (state, hashes, validity of a candidate value), the compute layer called directly with the same configuration, closed forms (2 pi f_m x_r, the
circle of 25 points), the AST of the module. Tolerances: equalities of arrays / numbers copied from the compute layer are EXACT; closed forms of float64 expressions 1e-12 relative (the 15-digit
clean display of the widgets is the only rounding).
"""
import ast
import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from test_lab_view_b_common import (C, CB, L, TB, U, V, World, fresh_value, table_rows)  # noqa: E402


@pytest.fixture(scope="module")
def world():
    w = World()
    yield w


@pytest.fixture
def w(world):
    world.reset()
    yield world
    assert world.ctrl.debouncer.errors == []                    # no swallowed exception in any debounced update
    for p in world.panels.values():
        assert p.errors == [], p.errors


# ============================================================================================================ the module is display only
def test_the_module_holds_no_numerical_engine():
    """AST: the only imports are the standard helpers, numpy (display copies) and the lab layers; numpy is touched only for type tests; no FFT / filter / fit / math call exists."""
    tree = ast.parse(Path(V.__file__).read_text(encoding="utf-8"))
    mods, rel = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                rel |= {a.name for a in n.names}
            else:
                mods.add((n.module or "").split(".")[0])
    assert mods <= {"__future__", "dataclasses", "hashlib", "html", "io", "re", "types", "numpy"}, mods
    assert rel == {"lab_chain", "lab_compute_b", "lab_core", "lab_text_b", "lab_ui", "LabRefusal"}, rel
    np_attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "np"}
    assert np_attrs <= {"ndarray", "floating", "integer", "bool_"}, np_attrs                  # type tests only: no array arithmetic
    banned = {"fft", "ifft", "rfft", "convolve", "correlate", "polyfit", "lstsq", "linalg", "interp", "unwrap", "angle", "log10", "sqrt", "exp", "sin", "cos", "abs", "mean", "std", "median"}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not (attrs & banned), attrs & banned


def test_only_the_widget_api_of_ipywidgets_7_7_and_8_is_used():
    src = Path(V.__file__).read_text(encoding="utf-8")
    used = set(re.findall(r"\bW\.([A-Z][A-Za-z0-9]+)\b", src))
    assert used <= {"Accordion", "Button", "Checkbox", "Dropdown", "FloatText", "HBox", "HTML", "HTMLMath", "IntText", "Tab", "VBox"}, used
    # the 8-only traits are not referenced (the tooltip goes through lab_ui._tip, which tests for the trait)
    assert "titles=" not in src and ".titles" not in src and "TabBar" not in src


# ============================================================================================================ controls are real parameters
@pytest.mark.parametrize("block", V.BLOCKS_B)
def test_every_control_of_the_compute_layer_has_a_widget_bound_to_its_field(w, block):
    panel = w.panels[block]
    specs = CB.controls(block, w.state)
    assert [s.path for s in specs] == list(CB.control_paths(block, w.state))
    tree = {id(x) for x in U.walk(panel.widget)}
    for s in specs:
        row = w.ctrl.rows.get(s.path)
        assert row is not None and row.spec.path == s.path, s.path
        assert id(row.box) in tree, f"{s.path}: its widget is not in the panel of {block}"
        assert row.widget.value == row.to_widget(L.get_field(w.state, s.path)) or row.widget.disabled, s.path
        assert s.tooltip, s.path
        assert (s.invalidates_integrated and s.invalidates_isolated) or s.display_only, f"{s.path}: no declared invalidation"
        assert s.path in L.field_registry(w.state)                                         # a registered lab field


@pytest.mark.parametrize("block", V.BLOCKS_B)
def test_every_control_changes_its_state_field_and_invalidates_what_lab_core_says(w, block):
    panel, ctrl = w.panels[block], w.ctrl
    paths = [s.path for s in CB.controls(block, w.state)]
    done, skipped = [], []
    for path in paths:
        row = ctrl.rows[path]
        st0 = w.state
        if row.widget.disabled:
            active, why = U._is_active(st0, path)
            assert not active or row.auto is not None, f"{path} is disabled although the lab rule says it is active"
            if not active:
                assert row.reason and "inactive" in row.reason, path                    # disabled WITH the reason
            skipped.append(path)
            continue
        v = fresh_value(row, st0)
        if v is None:
            skipped.append(path)
            continue
        flat0 = L.to_flat(st0)
        w0 = row.widget.value
        row.widget.value = row.to_widget(v)
        eff = row.widget.value                                                                  # a slider keeps the value inside its rail: what the widget holds is what the state must follow
        if eff == w0:
            skipped.append(path)
            continue
        st1 = w.state
        new = L.get_field(st1, path)
        assert new == row.to_state(eff), path
        if isinstance(v, float) and eff == row.to_widget(v):
            assert abs(new - v) <= 1e-12 * max(abs(v), 1e-300) + 1e-300, path                  # the clean 15-digit display is the only rounding
        flat1 = L.to_flat(st1)
        assert {k for k in flat1 if flat1[k] != flat0.get(k)} == {path}, path                   # exactly the intended field moved
        changed = L.changed_blocks(st0, st1)
        mode = st1.mode
        assert set(changed) <= set(row.spec.invalidates(mode)), (path, changed)
        assert panel.last_change["changed"] == tuple(changed) and panel.last_change["paths"] == (path,)
        done.append(path)
        w.store.set(path, L.get_field(st0, path))                                              # restore EXACTLY (the next field starts from the default scene)
        assert L.get_field(w.state, path) == L.get_field(st0, path) and row.widget.value == w0, path
    assert len(done) >= {"B4": 11, "B5": 11, "B6": 10}[block], (done, skipped)
    for p in skipped:
        row = ctrl.rows[p]
        assert row.widget.disabled or fresh_value(row, w.state) is None or hasattr(row.widget, "min")      # skipped = inactive, no other value accepted by lab_core, or clamped by a slider rail


# ============================================================================================================ derived quantities, validity and tables
@pytest.mark.parametrize("block", V.BLOCKS_B)
def test_the_derived_table_is_the_compute_layers(w, block):
    panel = w.panels[block]
    res = panel.display_results()
    want = CB.derived_quantities(block, w.state, res)
    got = panel.derived()
    assert list(got) == list(want)
    for k in want:
        a, b = got[k].value, want[k].value
        assert (a == b) or (isinstance(a, float) and np.isnan(a) and np.isnan(b)), k
        assert got[k].status == want[k].status and got[k].unit == want[k].unit
    shown = table_rows(panel.derived_widget.value)
    assert list(shown) == list(want)
    for k, d in want.items():
        assert shown[k] == V.format_value(d.value, d.unit), k
        assert V.derived_chip(d.status) in panel.derived_widget.value
    # statuses are the project vocabulary (never a bare 'valid')
    assert {d.status for d in want.values()} <= set(C.DERIVED_STATUSES)


def test_the_displayed_peak_speed_is_the_closed_form_of_the_oscillation(w):
    t = w.state.targets.targets[0]
    shown = table_rows(w.panels["B4"].derived_widget.value)["t1.peak_speed_mps"]
    want = 2.0 * np.pi * t.osc_frequency_hz * t.osc_amplitude_m                                  # v_pk = 2 pi f_m x_r (the mechanical frequency, NOT a Doppler frequency)
    assert shown == U.eng_format(want, "m/s")
    v = w.panels["B4"].derived()["t1.peak_speed_mps"].value
    assert abs(v - want) <= 1e-12 * want
    assert "t1.mechanical_frequency_hz" in table_rows(w.panels["B4"].derived_widget.value)     # f_m and the Doppler are different rows


@pytest.mark.parametrize("block", V.BLOCKS_B)
def test_the_validity_conditions_are_those_of_the_displayed_configuration(w, block):
    panel = w.panels[block]
    got = panel.validity()
    want = TB.evaluate_validity(block, w.state)
    assert [(r.pid, r.status, r.message) for r in got] == [(r.pid, r.status, r.message) for r in want]
    assert panel.validity_widget.value == TB.validity_html(want)
    assert TB.worst_status(want) in re.sub(r"<[^>]+>", " ", panel.validity_chip.value)
    # a change that breaks a condition is displayed at once (the periods condition: a slower oscillation than 3 periods in the record)
    if block == "B4":
        t = w.state.targets.targets[0]
        w.ctrl.rows["targets[t1].osc_frequency_hz"].widget.value = 1e-3
        again = {r.pid: r.status for r in panel.validity()}
        assert again == {r.pid: r.status for r in TB.evaluate_validity("B4", w.state)}
        assert again["V4-PERIODS"] != "OK" and {r.pid: r.status for r in got}["V4-PERIODS"] == "OK", again
    if block == "B6":
        assert "V6-SUM" in {r.pid for r in got}


def test_physical_versus_equivalent_table_of_scope_6(w):
    p = w.panels["B6"]
    ph = CB.physical_vs_equivalent(w.state, p.display_results())
    html = p.physical_widget.value
    for name, d in ph.items():
        assert f"<code>{name}</code>" in html and V.derived_chip(d.status) in html
    assert ph["leakage_feedthrough"].status == "NOT_EVALUATED"                                     # supported by the engine, not a lab field: stated, not drawn
    assert ph["sum_component"].status in ("EVALUATED", "NOT_EVALUATED") and "complex_z" in ph
    w.ctrl.rows["mixer.architecture"].widget.value = "real"
    w.settle()
    ph2 = CB.physical_vs_equivalent(w.state, p.display_results())
    assert ph2["complex_z"].status == "NOT_EVALUATED" and V.derived_chip("NOT_EVALUATED") in p.physical_widget.value


# ============================================================================================================ geometry reads the lab state only
def test_geometry_follows_every_edit_without_a_block_run(w):
    p4 = w.panels["B4"]
    p4.select_plot("s4.geometry")
    pp = p4.plots["s4.geometry"]
    n0 = w.ctrl.count("compute", "B4")
    w.ctrl.rows["targets[t1].range_m"].widget.value = 1.25
    w.ctrl.debouncer.cancel("auto")                                           # the automatic block update is NOT run: only the live geometry
    w.settle()
    assert w.ctrl.count("compute", "B4") == n0 and w.ctrl.block_status("B4") == "STALE"
    want = CB.s4_geometry(w.state, None)
    assert pp.pd.status == "EVALUATED" and pp.views[0].overlay is None                          # current although the block is obsolete
    for t in want.traces():
        assert np.array_equal(pp.pd.trace(t.name).y, t.y)
    circle = pp.pd.trace("t1 (oscillating target)").y
    assert abs(np.mean(circle[:-1]) - 1.25) <= 1e-12                                          # the marker is centred at R u = 1.25 m (25 points, the last repeats the first)
    assert pp.views[0].plane_param and pp.views[0].xrange.layout.display == "none"            # a map has no x window
    assert pp.views[0].last_axis_labels[0].startswith("along boresight") and pp.views[0].last_axis_labels[1].startswith("across boresight")
    assert pp.views[0].spec.panels[0].equal_axis                                              # equal scales: distances are true
    w.settle()


def test_the_geometry_is_current_even_when_its_tab_is_not_open(w):
    """An obsolete map must never be on screen or in the oscilloscope: the geometry (state only, a few ms) is refreshed at every edit, whichever tab is open."""
    p4 = w.panels["B4"]
    p4.select_plot("s4.geometry")
    p4.select_plot("s4.signals")
    pp = p4.plots["s4.geometry"]
    w.ctrl.rows["targets[t1].range_m"].widget.value = 1.4
    assert abs(np.mean(pp.pd.trace("t1 (oscillating target)").y[:-1]) - 1.4) <= 1e-12
    e = next(e for e in w.ctrl.registry.entries() if e.source == "s4.geometry" and e.label == "t1 (oscillating target)")
    assert abs(np.mean(e.trace.y[:-1]) - 1.4) <= 1e-12                                              # the oscilloscope entry is the NEW map
    w.ctrl.rows["targets[t1].enabled"].widget.value = False
    assert pp.pd.status == "REFUSED" and not any(x.source == "s4.geometry" for x in w.ctrl.registry.entries())
    w.ctrl.rows["targets[t1].enabled"].widget.value = True
    w.settle()
    assert pp.pd.status == "EVALUATED" and any(x.source == "s4.geometry" for x in w.ctrl.registry.entries())


def test_geometry_is_refused_with_the_named_parameter_when_no_target_is_enabled(w):
    p4 = w.panels["B4"]
    p4.select_plot("s4.geometry")
    w.ctrl.rows["targets[t1].enabled"].widget.value = False
    w.settle()
    pp = p4.plots["s4.geometry"]
    assert pp.pd.status == "REFUSED" and pp.pd.reasons[0].parameter == "targets"
    assert pp.views[0].widget.layout.display == "none" and "L-NO-TARGET" in U.__dict__.get("x", "") + pp.reasons.value
    assert not any(e.source == "s4.geometry" for e in w.ctrl.registry.entries())


# ============================================================================================================ stale, refused, not computed
def test_a_change_makes_only_the_downstream_blocks_obsolete_and_nothing_stale_is_shown_as_current(w):
    p4, p5, p6 = w.panels["B4"], w.panels["B5"], w.panels["B6"]
    p6.render_all()
    p5.render_all()
    n = {b: w.ctrl.count("compute", b) for b in ("B4", "B5", "B6")}
    w.ctrl.rows["mixer.lo_amplitude_v"].widget.value = 1000.0 * 0.4                                 # mV
    st = w.status()
    assert st == {"B4": "CURRENT", "B5": "CURRENT", "B6": "STALE"}, st                          # upstream scopes keep their current results
    for pid, pp in p6.plots.items():
        for v in pp.views:
            assert v.overlay == "STALE" and v.stale and "STALE" in V._plain(pp.status.value), pid
    assert all(e.stale for e in w.ctrl.registry.entries() if e.block == "B6")
    assert not any(e.stale for e in w.ctrl.registry.entries() if e.block in ("B4", "B5"))
    d6 = p6.derived()
    assert d6["block_status"].status == "NOT_EVALUATED" and "total_output_evaluated" not in d6 and "voltage_conversion" not in d6      # no number of the obsolete result is shown
    assert "STALE" in V._plain(p6.derived_widget.value) and "not shown" in V._plain(p6.derived_widget.value)
    assert "STALE" in V._plain(p6.status_html.value)
    w.settle()
    assert w.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"}
    assert {b: w.ctrl.count("compute", b) for b in n} == {"B4": n["B4"], "B5": n["B5"], "B6": n["B6"] + 1}
    assert all(v.overlay is None for pp in p6.plots.values() for v in pp.views) and not any(e.stale for e in w.ctrl.registry.entries())
    assert p6.derived()["block_status"].value == "EVALUATED" and "total_output_evaluated" in p6.derived() and "not shown" not in V._plain(p6.derived_widget.value)
    assert p6.last_change["paths"] == ("mixer.lo_amplitude_v",)


def test_upstream_change_is_propagated_and_recomputed_downstream_in_integrated_mode(w):
    p5 = w.panels["B5"]
    p5.select_plot("s5.echoes_sum")
    sha = p5.plots["s5.echoes_sum"].views[0].png_sha256
    n5 = w.ctrl.count("compute", "B5")
    w.ctrl.rows["targets[t1].range_m"].widget.value = 2.0
    assert w.status() == {"B4": "STALE", "B5": "STALE", "B6": "STALE"}
    assert p5.plots["s5.echoes_sum"].views[0].overlay == "STALE"
    w.settle()
    assert w.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"} and w.ctrl.count("compute", "B5") == n5 + 1
    assert p5.plots["s5.echoes_sum"].views[0].png_sha256 != sha and p5.plots["s5.echoes_sum"].views[0].overlay is None
    # the displayed echo is that of the displayed range: the output amplitude falls as R^-2 (radar equation); readout of the single echo against the compute layer
    pd = CB.plot_data("s5.echoes_sum", w.state, p5.display_results(), p5.options("s5.echoes_sum"))
    assert pd.status == "EVALUATED" and np.array_equal(pd.trace("coherent sum").y, p5.plots["s5.echoes_sum"].pd.trace("coherent sum").y, equal_nan=True)


def test_refused_upstream_block_blocks_the_scope_with_the_root_cause_and_shows_no_figure(w):
    p4, p5 = w.panels["B4"], w.panels["B5"]
    p4.select_plot("s4.signals")
    p5.select_plot("s5.echoes_sum")
    for p in w.panels.values():
        p.render_all()
    assert p4.plots["s4.signals"].views and p5.plots["s5.echoes_sum"].views and {e.block for e in w.ctrl.registry.entries()} == {"B4", "B5", "B6"}
    w.store.set("propagation.clutter", "requested")                              # clutter is DEFERRED: REFUSED by name
    assert w.status() == {"B4": "NOT_EVALUATED", "B5": "NOT_EVALUATED", "B6": "NOT_EVALUATED"}
    for p, pid in ((p4, "s4.signals"), (p5, "s5.echoes_sum")):
        pp = p.plots[pid]
        assert pp.pd.status == "NOT_EVALUATED" and not pp.pd.has_data
        assert all(v.widget.layout.display == "none" for v in pp.views)
        txt = V._plain(pp.reasons.value)
        assert "clutter" in txt and "R-CLUTTER" in txt and "upstream B3" in txt, txt        # the NAMED parameter, root cause first
        assert "NOT EVALUATED" in V._plain(pp.status.value)
    assert {e.source for e in w.ctrl.registry.entries()} == {"s4.geometry"}      # nothing obsolete reaches the oscilloscope, in the open tab or in the others (the geometry reads the state only)
    assert w.ctrl.bars["B4"].run_button.disabled and w.ctrl.bars["B5"].run_button.disabled     # Run is blocked, with the reason in the tooltip / note
    assert "NOT EVALUATED" in V._plain(w.ctrl.bars["B4"].badge.value)
    assert p4.derived()["block_status"].status == "NOT_EVALUATED"
    w.store.set("propagation.clutter", "none")
    w.settle()
    assert w.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"}
    assert p4.plots["s4.signals"].views[0].widget.layout.display == "" and p4.plots["s4.signals"].pd.status == "EVALUATED"


def test_no_enabled_target_is_refused_by_name_in_every_scope(w):
    w.ctrl.rows["targets[t1].enabled"].widget.value = False
    assert w.status() == {"B4": "REFUSED", "B5": "NOT_EVALUATED", "B6": "NOT_EVALUATED"}
    for b, p in w.panels.items():
        p.select_plot(list(p.plots)[1])
        pp = p.plots[list(p.plots)[1]]
        txt = V._plain(pp.reasons.value)
        assert "targets" in txt and "L-NO-TARGET" in txt, (b, txt)
        assert "REFUSED" in V._plain(p.status_html.value) or "NOT EVALUATED" in V._plain(p.status_html.value)
    w.ctrl.rows["targets[t1].enabled"].widget.value = True
    w.settle()
    assert w.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"}


def test_the_compute_names_the_engine_parameter_of_a_refusal():
    """`ScopePanel._refusal_of` (what the controller shows when the engine refuses at run): the NAMED parameter, the root cause of an upstream refusal first."""
    st = L.set_field(L.default_state("scaled_educational"), "propagation.clutter", "requested")
    wd = World(state=st, start=False)
    p4 = wd.panels["B4"]
    out = wd.runner.run(st, "B4", explicit=True, blocks=("B4",), with_truth=False).blocks["B4"]
    assert out.status == "NOT_EVALUATED"
    exc = p4._refusal_of(out, st)
    assert isinstance(exc, L.LabRefusal) and exc.parameter == "clutter" and "upstream B3" in str(exc)
    with pytest.raises(L.LabRefusal) as ei:
        p4._compute(st)
    assert ei.value.parameter == "clutter"


# ============================================================================================================ the Run requirement (expensive class)
def test_laboratory_class_scene_waits_for_run_and_never_shows_a_stale_result_as_current():
    wd = World("lab_class_example")
    p4, ctrl = wd.panels["B4"], wd.ctrl
    assert wd.status() == {"B4": "NOT_COMPUTED", "B5": "NOT_COMPUTED", "B6": "NOT_COMPUTED"} and [ctrl.count("compute", b) for b in V.BLOCKS_B] == [0, 0, 0]
    assert ctrl.block_cost("B4")[0] == "run" and "cost class: run" in V._plain(ctrl.bars["B4"].cost.value)
    for b in V.BLOCKS_B:                                                                              # the Run button of a block that waits for Run is ENABLED (a disabled button would trap the learner)
        assert ctrl.bars[b].run_button.disabled is False and ctrl.bars[b].run_button.description == "Run", b
    p4.select_plot("s4.signals")
    pp = p4.plots["s4.signals"]
    assert not pp.pd.has_data and "NOT COMPUTED" in V._plain(pp.status.value) and "press Run" in V._plain(pp.reasons.value)
    assert "press Run" in V._plain(p4.status_html.value) and "nothing is recomputed automatically" in V._plain(p4.status_html.value)
    assert all(v.widget.layout.display == "none" for v in pp.views)
    p4.select_plot("s4.geometry")
    assert p4.plots["s4.geometry"].pd.status == "EVALUATED"                          # the geometry reads the state only: no Run needed
    ctrl.bars["B4"].run_button.click()                                                # the explicit Run
    assert wd.status()["B4"] == "CURRENT" and ctrl.count("compute", "B4") == 1
    p4.select_plot("s4.position")
    pos = p4.plots["s4.position"]
    assert pos.pd.status == "EVALUATED" and pos.views[0].overlay is None
    # R(t) of the displayed figure is the closed form R_mean + x_r sin(2 pi f_m t + phi) at the sample's own time
    t0 = wd.state.targets.targets[0]
    row = pos.readout(0)[0]
    x = row.x
    want = t0.range_m + t0.osc_amplitude_m * np.sin(2 * np.pi * t0.osc_frequency_hz * x + t0.osc_phase_rad)
    assert abs(row.value - want) <= 1e-9 * t0.range_m                                  # the retarded-time model differs from the closed form by far less than 1e-9 R at 0.2 Hz
    ctrl.rows["targets[t1].range_m"].widget.value = 1.7
    wd.settle()
    assert wd.status()["B4"] == "STALE" and ctrl.count("compute", "B4") == 1             # an expensive block is NOT recomputed by a change
    assert pos.views[0].overlay == "STALE" and "STALE" in V._plain(pos.status.value)
    ctrl.bars["B4"].run_button.click()
    assert wd.status()["B4"] == "CURRENT" and pos.views[0].overlay is None and ctrl.count("compute", "B4") == 2


# ============================================================================================================ display options of a plot
def _first_other_choice(spec):
    return next((c for c in spec.choices if c != spec.default), None)


def test_every_option_of_every_plot_has_a_widget_and_an_alternative_value_reaches_the_plot(w):
    n_checked = 0
    for b, p in w.panels.items():
        for pid, pp in p.plots.items():
            specs = CB.option_specs(pid)
            assert set(pp.option_rows) == {s.name for s in specs}, pid
            p.select_plot(pid)
            for s in specs:
                row = pp.option_rows[s.name]
                assert U.tag_class(f"opt:{pid}:{s.name}") in row.widget._dom_classes
                alt = None
                if s.kind == "choice":
                    alt = _first_other_choice(s)
                elif s.kind == "bool":
                    alt = not s.default
                elif s.kind == "int" and s.name in ("window_n_samples", "noise_n_samples"):
                    alt = 2048
                if alt is None:
                    continue
                cur = dict(pp.options)
                pp.set_option(s.name, alt)
                assert pp.options[s.name] == alt and {k: v for k, v in pp.options.items() if k != s.name} == {k: v for k, v in cur.items() if k != s.name}
                w.settle()
                assert pp.pd.options[s.name] == alt, (pid, s.name)                                # the plot was redrawn with it
                assert pp.pd.options == CB.check_options(pid, pp.options)
                pp.set_option(s.name, cur[s.name])
                w.settle()
                n_checked += 1
    assert n_checked >= 30
    for p in w.panels.values():
        for pp in p.plots.values():
            assert pp.options == CB.default_options(pp.pid)


def test_s5_three_viewing_modes_do_not_disable_the_physical_target(w):
    """Selecting an echo for visualization must NOT deactivate the physical target (single / separate / coherent are display modes)."""
    wd = World(state=L.preset_state("ref_sawtooth_iq_multi_scaled_noif"))
    if wd.status()["B5"] == "NOT_COMPUTED":                                                           # three echoes at 20 090 samples are a 'run' class recomputation: press Run
        wd.ctrl.bars["B5"].run_button.click()
    p5 = wd.panels["B5"]
    p5.select_plot("s5.echoes_sum")
    pp = p5.plots["s5.echoes_sum"]
    ids = [t.id for t in wd.state.targets.targets]
    assert len(ids) == 3 and wd.status()["B5"] == "CURRENT"
    h0 = L.block_hash(wd.state, "B5")
    seen = {}
    for mode in ("single", "separate", "coherent"):
        pp.set_option("mode", mode)
        wd.settle()
        seen[mode] = pp.pd.trace_names()
        assert L.block_hash(wd.state, "B5") == h0 and [t.enabled for t in wd.state.targets.targets] == [True] * 3      # the scene is untouched
        assert wd.ctrl.block_status("B5") == "CURRENT"
    assert len(seen["coherent"]) == 1 and "coherent sum" in seen["coherent"]
    assert sum(1 for n in seen["separate"] if n.startswith("echo ")) == 3
    assert sum(1 for n in seen["single"] if n.startswith("echo ")) == 1
    pp.set_option("mode", "single")
    tid_row = pp.option_rows["target"]
    assert [o[1] for o in tid_row.widget.options] == [V.AUTO_TARGET] + ids                          # a real value (never None: a None selection renders blank in the browser)
    pp.set_option("target", "t3")
    wd.settle()
    echoes = [n for n in pp.pd.trace_names() if n.startswith("echo ")]
    assert len(echoes) == 1 and wd.state.targets.by_id("t3").name in echoes[0], echoes              # the echo of the SELECTED target t3
    assert [t.enabled for t in wd.state.targets.targets] == [True] * 3
    coherent = pp.pd.trace("coherent sum").y if "coherent sum" in pp.pd.trace_names() else None
    pp.set_option("mode", "coherent")
    wd.settle()
    if coherent is not None:                                                                         # the coherent sum is the sum of ALL echoes whatever echo is selected
        assert np.array_equal(pp.pd.trace("coherent sum").y, coherent, equal_nan=True)


def test_an_invalid_numeric_option_is_refused_by_name_and_reverts_never_clamped(w):
    p4 = w.panels["B4"]
    p4.select_plot("s4.signals")
    pp = p4.plots["s4.signals"]
    row = pp.option_rows["window_n_samples"]
    before = dict(pp.options)
    row.widget.value = 8                                                          # below the engine minimum of the window (16): LabRefusal 'options.window_n_samples'
    assert "options.window_n_samples" in V._plain(row.chip.value) and "REFUSED" in V._plain(row.chip.value)
    assert pp.options == before and row.widget.value == before["window_n_samples"]
    assert any(e[0] == "option_rejected" and e[2] == "window_n_samples" for e in w.ctrl.events)
    assert w.ctrl.debouncer.pending() == ()                                       # nothing was scheduled for a refused value
    with pytest.raises(L.LabRefusal):
        CB.check_options("s4.signals", {"window_n_samples": 8})                   # the same refusal as the compute layer's
    row.widget.value = 2048
    assert row.chip.value == "" and pp.options["window_n_samples"] == 2048
    pp.set_option("window_n_samples", 1024)
    w.settle()


def test_an_engine_refusal_of_an_option_is_shown_with_its_named_parameter_and_clears_when_corrected(w):
    p4 = w.panels["B4"]
    p4.select_plot("s4.spectra")
    pp = p4.plots["s4.spectra"]
    assert pp.pd.status == "EVALUATED" and pp.views[0].spec is not None
    pp.set_option("n_fft", 8)                                                    # below the record length: the engine REFUSES (parameter n_fft), never a silent truncation
    w.settle()
    assert pp.pd.status == "REFUSED" and pp.pd.reasons[0].parameter == "n_fft"
    assert "n_fft" in V._plain(pp.reasons.value) and "REFUSED" in V._plain(pp.status.value)
    assert all(v.widget.layout.display == "none" for v in pp.views) and not any(e.source.startswith("s4.spectra") for e in w.ctrl.registry.entries())
    assert w.ctrl.block_status("B4") == "CURRENT"                                # the BLOCK is fine; the display option is what the engine refuses
    pp.set_option("n_fft", None)
    w.settle()
    assert pp.pd.status == "EVALUATED" and pp.views[0].widget.layout.display == "" and "n_fft" not in V._plain(pp.reasons.value)


def test_option_availability_agrees_with_the_compute_layer():
    """The state-dependent option rules known to the view (RF-rate view, noise realization, masked 'refuse') are compared with the compute layer on a laboratory-class and scaled scenes,
    CW / sawtooth / triangle, noise budget on / off: an available value is EVALUATED, an unavailable one is NOT_EVALUATED / REFUSED with the parameter the view names."""
    cases = []
    sc = L.default_state("scaled_educational")
    scn = L.set_field(sc, "rx.noise_enabled", True)
    cw = L.set_fields(sc, {"generator.kind": "cw", "generator.phase_model": "vco"})
    cwn = L.set_field(cw, "rx.noise_enabled", True)
    tri = L.set_fields(scn, {"generator.kind": "triangle", "generator.phase_model": "vco"})
    lab = L.set_fields(L.default_state("lab_class_example"), {"record.n_samples": 4000, "rx.noise_enabled": True})
    probes = (("s4.signals", "signal_view", "rf_waveform"), ("s4.spectra", "signal_view", "rf_waveform"), ("s6.rf_lo", "signal_view", "rf_waveform"),
              ("s5.before_after", "noise", "realization"), ("s5.spectra", "noise", "realization"), ("s5.spectra", "masked", "refuse"), ("s6.spectra", "masked", "refuse"))
    for name, st in (("scaled sawtooth", sc), ("scaled sawtooth noise", scn), ("scaled cw", cw), ("scaled cw noise", cwn), ("scaled triangle noise", tri), ("lab sawtooth noise", lab)):
        run = C.ChainRunner().run(st, "B6", explicit=True, blocks=("B4", "B5", "B6"), with_truth=False)
        for pid, opt, val in probes:
            ok, param, why = V.option_availability(pid, opt, val, st)
            pd = CB.plot_data(pid, st, run, {opt: val})
            if ok:
                assert pd.status == "EVALUATED", (name, pid, opt, pd.status, [r.text for r in pd.reasons])
            else:
                assert pd.status in ("NOT_EVALUATED", "REFUSED") and pd.reasons[0].parameter == param, (name, pid, opt, pd.status, [(r.parameter, r.text) for r in pd.reasons])
                assert why
            cases.append((name, pid, opt, ok))
    assert {c[3] for c in cases} == {True, False} and len(cases) == 42
    assert sum(1 for c in cases if c[2] == "noise" and c[3]) == 2                                      # only the CW scene with the noise budget on supports the realization
    for pid, opt, val in (("s4.signals", "signal_view", "envelope_window"), ("s5.spectra", "noise", "off"), ("s6.rf_lo", "signal_view", "phasor"), ("s6.spectra", "masked", "segment")):
        assert V.option_availability(pid, opt, val, lab)[0] is True                                   # the other choices are always available


def test_unavailable_choices_are_labelled_in_the_dropdown_with_the_raw_value_kept(w):
    p6 = w.panels["B6"]
    row = p6.plots["s6.rf_lo"].option_rows["signal_view"]
    labels = {v: lab for lab, v in row.widget.options}
    assert labels["rf_waveform"] == "rf_waveform" and labels["phasor"] == "phasor"             # the scaled scene supports the RF-rate view
    w.store.replace(L.default_state("lab_class_example"))
    labels = {v: lab for lab, v in row.widget.options}
    assert "NOT_EVALUATED" in labels["rf_waveform"] and labels["phasor"] == "phasor" and row.widget.value == "phasor"
    w.store.replace(L.default_state("scaled_educational"))
    w.settle()


# ============================================================================================================ the target editor
def test_target_editor_adds_removes_enables_and_edits_targets_independently(w):
    p4 = w.panels["B4"]
    te = p4.targets
    t1 = w.state.targets.targets[0]
    te.add_button.click()
    st = w.state
    assert [t.id for t in st.targets.targets] == ["t1", "t2"] and st.targets.targets[0] == t1             # the other target is untouched
    assert "target t2 added" in V._plain(te.message.value) and "blocks made obsolete (integrated)" in V._plain(te.message.value)
    assert set(L.changed_blocks(L.set_field(st, "targets[t2].enabled", False), st)) <= set(CB.add_target(L.default_state("scaled_educational")).invalidated_integrated)
    assert te.row("t2")["remove"].disabled is False and "targets[t2].range_m" in w.ctrl.rows
    # editing t2 only moves t2
    w.ctrl.rows["targets[t2].range_m"].widget.value = 2.2
    assert w.state.targets.by_id("t2").range_m == 2.2 and w.state.targets.by_id("t1") == t1
    # enable / disable are independent
    w.ctrl.rows["targets[t1].enabled"].widget.value = False
    assert [t.enabled for t in w.state.targets.targets] == [False, True]
    w.settle()
    assert w.ctrl.block_status("B4") == "CURRENT" and p4.derived()["n_targets"].value == 1
    p4.select_plot("s4.geometry")
    g = p4.plots["s4.geometry"].pd
    assert any(n.endswith("(disabled)") for n in g.trace_names())                                    # a disabled target is drawn as a cross, not removed
    w.ctrl.rows["targets[t1].enabled"].widget.value = True
    # a motion switch shows the fields of that motion only
    w.ctrl.rows["targets[t2].motion"].widget.value = "constant_velocity"
    assert te.row("t2")["fields"]["velocity_mps"].box.layout.display == "" and te.row("t2")["fields"]["osc_amplitude_m"].box.layout.display == "none"
    assert te.row("t1")["fields"]["velocity_mps"].box.layout.display == "none" and te.row("t1")["fields"]["osc_amplitude_m"].box.layout.display == ""
    # remove
    te.remove("t2")
    assert [t.id for t in w.state.targets.targets] == ["t1"] and "targets[t2].range_m" not in w.ctrl.rows
    te.remove("t1")                                                                                    # the last target cannot be removed: refused by name
    assert [t.id for t in w.state.targets.targets] == ["t1"] and "REFUSED" in V._plain(te.message.value) and "targets" in V._plain(te.message.value)
    assert te.row("t1")["remove"].disabled is True
    w.settle()


def test_reference_scenes_of_ext_reference_load_only_the_targets(w):
    p4 = w.panels["B4"]
    te = p4.targets
    opts = [o[1] for o in te.ref_select.options]
    assert opts[0] == V.AUTO_TARGET and len(opts) == 3 and all("_scaled_" in n for n in opts[1:])             # the scenes of the CURRENT scale
    before = {k: v for k, v in L.to_flat(w.state).items() if not k.startswith("targets")}
    te.ref_select.value = next(n for n in opts if n and "_multi_" in n)
    te.ref_load.click()
    assert [t.id for t in w.state.targets.targets] == ["t1", "t2", "t3"]
    assert [t.motion for t in w.state.targets.targets] == ["oscillating", "static", "constant_velocity"]
    assert w.state.targets.targets == CB.reference_targets(w.state, te.ref_select.value)
    assert {k: v for k, v in L.to_flat(w.state).items() if not k.startswith("targets")} == before    # only the targets changed
    assert "reference scene" in V._plain(te.message.value) and "3 target(s)" in V._plain(te.message.value)
    assert [t.id for t in w.state.targets.targets] == [r for r in te._rows]
    assert len(te.summary.value.split("<li>")) == 4
    w.settle()
    assert w.ctrl.block_cost("B4")[0] == "run" and w.ctrl.block_status("B4") == "STALE"             # three echoes at 20 090 samples exceed the automatic budget: an explicit Run is required
    w.ctrl.bars["B4"].run_button.click()
    assert w.ctrl.block_status("B4") == "CURRENT"
    te.ref_button.click()                                                                              # '0.2 Hz reference': the default scene of the scale
    assert [t.id for t in w.state.targets.targets] == ["t1"] and w.state.targets.targets == CB.reference_targets(w.state)
    te.ref_select.value = V.AUTO_TARGET
    te.ref_load.click()
    assert "REFUSED" in V._plain(te.message.value)                                                    # no scene selected: refused, nothing changes
    assert [t.id for t in w.state.targets.targets] == ["t1"]


def test_the_researchers_0_2_hz_case_is_the_laboratory_class_reference():
    wd = World("lab_class_example", start=False)
    te = wd.panels["B4"].targets
    wd.store.replace(L.set_field(wd.state, "targets", tuple(dataclass_replace_range(t, 3.0) for t in wd.state.targets.targets)))
    te.ref_button.click()
    t = wd.state.targets.targets[0]
    assert t.motion == "oscillating" and t.osc_frequency_hz == 0.2 and t.range_m == 1.5 and t.osc_amplitude_m == 3.0e-3        # the only value of the case that is not an example
    assert "0.2 Hz" in V._plain(te.summary.value) or "f_m = 0.2 Hz" in V._plain(te.summary.value)
    assert wd.state.targets.targets == CB.reference_targets("lab_class_example")


def dataclass_replace_range(t, r):
    import dataclasses
    return dataclasses.replace(t, range_m=r)


# ============================================================================================================ modes, cache, lazy rendering, oscilloscope
def test_isolated_mode_studies_a_block_on_the_canonical_upstream():
    wd = World(mode="isolated")
    p5, ctrl = wd.panels["B5"], wd.ctrl
    assert wd.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"}
    p5.select_plot("s5.echoes_sum")
    pp = p5.plots["s5.echoes_sum"]
    assert pp.pd.mode == "isolated" and "ISOLATED" in V._plain(pp.note.value)
    n = {b: ctrl.count("compute", b) for b in V.BLOCKS_B}
    wd.store.set("generator.bandwidth_hz", 0.8 * wd.state.generator.bandwidth_hz)                 # an upstream (B1) change: the isolated B4 ... B6 keep their canonical upstream
    assert wd.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"}
    wd.settle()
    assert {b: ctrl.count("compute", b) for b in V.BLOCKS_B} == n                                   # nothing was recomputed
    wd.store.set("rx.lna_gain_db", wd.state.rx.lna_gain_db + 3.0)                                   # the block's own parameter: only B5 (isolated: not B6)
    assert wd.status() == {"B4": "CURRENT", "B5": "STALE", "B6": "CURRENT"}
    wd.settle()
    assert {b: ctrl.count("compute", b) for b in V.BLOCKS_B} == {"B4": n["B4"], "B5": n["B5"] + 1, "B6": n["B6"]}
    ch = CB.add_target(wd.state)                                                                       # the target editor names the blocks made obsolete in the CURRENT mode
    assert ch.invalidated_isolated == ch.invalidated_integrated == ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")     # the target list is the SHARED scene: B3 ... B9 in both modes, and B2 (VAL fix ui-VAL-F03: one readout row per ENABLED target)
    wd.panels["B4"].targets.add_button.click()
    msg = V._plain(wd.panels["B4"].targets.message.value)
    assert "blocks made obsolete (isolated): B2, B3, B4, B5, B6, B7, B8, B9" in msg
    wd.panels["B4"].targets.remove("t2")
    wd.settle()
    wd.store.set("mode", "integrated")                                                                # every upstream block is now the user's: the results are obsolete
    assert wd.status() == {"B4": "STALE", "B5": "STALE", "B6": "STALE"}
    wd.settle()
    assert wd.status() == {"B4": "CURRENT", "B5": "CURRENT", "B6": "CURRENT"} and pp.pd.mode == "integrated" and "ISOLATED" not in V._plain(pp.note.value)


def test_a_runner_that_shares_the_store_cache_gives_the_same_displays():
    a, b = World(), World(shared_cache=True)
    assert b.runner.cache is b.store.cache and a.runner.cache is not a.store.cache
    for blk in V.BLOCKS_B:
        ra, rb = a.panels[blk].display_results(), b.panels[blk].display_results()
        assert type(rb[blk]) is C.BlockOut and rb[blk] is b.ctrl.cache.get(blk, b.state).result
        for pid in CB.PLOT_IDS[blk]:
            pa, pb = a.panels[blk].plot_data(pid), b.panels[blk].plot_data(pid)
            assert pa.status == pb.status == "EVALUATED"
            for ta, tb in zip(pa.traces(), pb.traces()):
                assert ta.name == tb.name and np.array_equal(ta.x, tb.x) and np.array_equal(ta.y, tb.y, equal_nan=True)


def test_rendering_is_lazy_per_tab_and_render_all_draws_every_plot():
    wd = World()
    p5 = wd.panels["B5"]
    drawn = [pid for pid, pp in p5.plots.items() if pp.views]
    assert drawn == ["s5.echoes_sum"]                                                               # only the selected tab was drawn
    p5.select_plot("s5.spectra")
    assert [pid for pid, pp in p5.plots.items() if pp.views] == ["s5.echoes_sum", "s5.spectra"]
    old = p5.plots["s5.echoes_sum"].pd.state_hash                                                   # the plot of the tab that is now hidden
    wd.store.set("rx.lna_gain_db", wd.state.rx.lna_gain_db + 1.0)
    wd.settle()
    assert p5.plots["s5.echoes_sum"].pd is None and old != L.block_hash(wd.state, "B5")           # a hidden tab is not redrawn (and holds no figure of the old result) ...
    assert p5.plots["s5.spectra"].pd.state_hash == L.block_hash(wd.state, "B5")                      # ... the visible one is
    p5.select_plot("s5.echoes_sum")                                                                  # the tab selected later is drawn from the NEW result
    assert p5.plots["s5.echoes_sum"].pd.state_hash == L.block_hash(wd.state, "B5") != old
    assert p5.plots["s5.before_after"].pd is None
    p5.render_all()
    assert all(pp.pd is not None and pp.pd.state_hash == L.block_hash(wd.state, "B5") for pp in p5.plots.values())
    assert len(p5.plots["s5.before_after"].views) == 2                                                # two x domains = two figures
    eager = World(lazy=False, blocks=("B5",))
    assert all(pp.pd is not None for pp in eager.panels["B5"].plots.values())


def test_a_hidden_tab_never_keeps_the_figure_of_an_out_of_date_result(w):
    """Found in the real browser: the controller clears the STALE watermark of EVERY figure of a block when a new result arrives; a figure in a tab that is not open would then show the OLD
    data as current (and publish it to the oscilloscope) until the tab is opened. The view withdraws it and draws it again when the tab is selected."""
    p5 = w.panels["B5"]
    p5.select_plot("s5.echoes_sum")
    p5.select_plot("s5.spectra")
    v = p5.plots["s5.echoes_sum"].views[0]
    old = p5.plots["s5.echoes_sum"].pd.state_hash
    assert v.spec is not None and any(e.source == "s5.echoes_sum" for e in w.ctrl.registry.entries())
    w.ctrl.rows["rx.lna_gain_db"].widget.value = w.state.rx.lna_gain_db + 3.0
    assert v.overlay == "STALE" and next(e for e in w.ctrl.registry.entries() if e.source == "s5.echoes_sum").stale     # obsolete: flagged, still the old figure
    w.settle()                                                                                      # a new result arrives; the open tab (spectra) is redrawn
    assert p5.plots["s5.spectra"].pd.state_hash == L.block_hash(w.state, "B5")
    assert v.spec is None and v.image.value == U.placeholder_png(v.size_px) and v.widget.layout.display == "none"           # the hidden tab holds no figure of the old result
    assert not any(e.source == "s5.echoes_sum" for e in w.ctrl.registry.entries())
    assert p5.plots["s5.echoes_sum"].pd is None and "not rendered yet" in V._plain(p5.plots["s5.echoes_sum"].status.value)
    p5.select_plot("s5.echoes_sum")
    assert v.spec is not None and v.image.value != U.placeholder_png(v.size_px) and len(v.image.value) > 5000 and v.overlay is None and v.widget.layout.display == ""
    assert p5.plots["s5.echoes_sum"].pd.state_hash == L.block_hash(w.state, "B5") != old
    assert any(e.source == "s5.echoes_sum" and not e.stale for e in w.ctrl.registry.entries())


def test_five_edits_inside_the_quiet_window_cause_one_recomputation(w):
    n = w.ctrl.count("compute", "B5")
    for g in (1.0, 2.0, 3.0, 4.0, 5.0):
        w.ctrl.rows["rx.gain_dbi"].widget.value = g
    assert w.ctrl.count("compute", "B5") == n and w.ctrl.debouncer.pending()
    w.settle()
    assert w.ctrl.count("compute", "B5") == n + 1 and w.state.rx.gain_dbi == 5.0


def test_the_global_oscilloscope_feed_follows_the_displayed_figures(w):
    reg = w.ctrl.registry
    for p in w.panels.values():
        p.render_all()
    src = {e.source for e in reg.entries()}
    want = {v.name for p in w.panels.values() for pp in p.plots.values() for v in pp.views}
    assert src == want and "s5.before_after#2" in src and "s6.spectra#2" in src
    assert all(e.trace is not None and e.block in ("B4", "B5", "B6") for e in reg.entries())
    labels = {e.label for e in reg.entries()}
    assert {"coherent sum", "I", "Q"} <= labels
    # every entry is the trace of a figure the learner sees
    for p in w.panels.values():
        for pp in p.plots.values():
            for v in pp.views:
                got = [e for e in reg.entries() if e.source == v.name]
                assert [e.label for e in got] == [l for pn in v.spec.panels for l in (x.label for x in pn.lines)]


# ============================================================================================================ plane figures, text, shared widgets
def test_the_iq_plane_has_equal_scales_and_the_x_window_controls(w):
    p6 = w.panels["B6"]
    p6.select_plot("s6.iq_plane")
    v = p6.plots["s6.iq_plane"].views[0]
    assert v.spec.is_plane and v.spec.panels[0].equal_axis and not v.plane_param
    assert v.spec.xlabel == "I" and v.spec.panels[0].ylabel == "Q"                                       # the compute layer names the axes of the I/Q plane
    assert v.xrange.layout.display != "none" and v.cursor.layout.display != "none"
    v.reset()
    # VAL2 fix ped-F03 moves the opening cursor onto a finite sample (it may now sit anywhere in the opening window); zoom clamps a cursor that the window leaves, so "reset gives the same
    # picture" is asserted for a cursor at the centre, which every window used here contains
    v.set_cursor(0.5)
    a = v.png_sha256
    v.zoom(4.0)                                                                                          # a time window of the trajectory: the plane is redrawn
    assert v.png_sha256 != a and v.xlim()[1] - v.xlim()[0] < 0.3 * (v.full_extent()[1] - v.full_extent()[0])
    v.reset()
    assert v.png_sha256 == a


def test_every_plot_shows_its_question_and_the_collapsed_seven_item_explanation(w):
    for b, p in w.panels.items():
        assert p.header.children[1] is p.theory and p.theory.selected_index is None and p.theory.children[0].selected_index is None and p.experiments.selected_index is None
        assert p.experiments.children[0].value == TB.experiments_html(b)
        assert [t for t in p.tabs.children] == [pp.widget for pp in p.plots.values()]
        for i, (pid, pp) in enumerate(p.plots.items()):
            assert p.tabs.get_title(i) == V.TAB_TITLES[pid]
            q = " ".join(U._text_items(TB.plot_text(pid).question))
            assert q.replace("&", "&amp;") in pp.question.value or q in pp.question.value
            assert pp.explanation.selected_index is None and getattr(pp.explanation, "_lab_tag", "") == f"plot-text:{pid}"
            assert pp.record_acc.selected_index is None


def test_a_field_two_scopes_share_has_one_widget(w):
    r5, r6 = w.panels["B5"].rows["mixer.noise_seed"], w.panels["B6"].rows["mixer.noise_seed"]
    assert r5 is r6 and w.ctrl.rows["mixer.noise_seed"] is r5
    assert id(r5.box) in {id(x) for x in U.walk(w.panels["B5"].widget)} and id(r5.box) in {id(x) for x in U.walk(w.panels["B6"].widget)}
    r5.widget.value = 7
    assert w.state.mixer.noise_seed == 7


def test_a_scale_change_rebuilds_the_controls_with_the_units_of_the_new_scale():
    wd = World(start=False)
    p5 = wd.panels["B5"]
    unit0 = wd.ctrl.rows["rx.f_ref_hz"].spec.display_unit
    wd.store.replace(L.default_state("lab_class_example"))
    row = wd.ctrl.rows["rx.f_ref_hz"]
    want = U.control_spec("rx.f_ref_hz", wd.state).display_unit
    assert row.spec.display_unit == want and row.widget.value == row.to_widget(wd.state.rx.f_ref_hz)
    assert row.spec.display_unit != unit0                                                              # the natural unit moved with the scale (kHz -> GHz)
    assert id(row.box) in {id(x) for x in U.walk(p5.widget)}                                          # the rebuilt row is the one in the panel
    wd.store.replace(L.default_state("scaled_educational"))
    assert wd.ctrl.rows["rx.f_ref_hz"].spec.display_unit == unit0


def test_the_change_line_names_the_blocks_made_obsolete_in_the_current_mode(w):
    p4, p6 = w.panels["B4"], w.panels["B6"]
    w.ctrl.rows["mixer.iq_gain_error"].widget.value = 0.02
    assert p6.last_change["changed"] == ("B6", "B7", "B8", "B9") and p4.last_change["changed"] == ("B6", "B7", "B8", "B9")
    txt = V._plain(p6.change_html.value)
    assert "mixer.iq_gain_error" in txt and "B6, B7, B8, B9" in txt and "(integrated)" in txt
    assert "this scope (B6): OBSOLETE" in txt and "later blocks made obsolete: B7, B8, B9" in txt
    t4 = V._plain(p4.change_html.value)
    assert "this scope (B4): unchanged" in t4 and "later blocks made obsolete: B6, B7, B8, B9" in t4       # B4 is upstream of the change: it keeps its result
    w.settle()

# ============================================================================================================ small pure helpers and the degraded path
def test_without_ipywidgets_the_panels_refuse_with_a_clear_message(monkeypatch):
    monkeypatch.setattr(V, "W", None)
    with pytest.raises(L.LabRefusal) as ei:
        V.ScopePanel(object(), "B4")
    assert ei.value.parameter == "ipywidgets" and "pip install" in str(ei.value)                       # a message, never a silent blank
    monkeypatch.undo()
    with pytest.raises(L.LabRefusal) as ei2:
        V.ScopePanel(object(), "B3")
    assert ei2.value.parameter == "block" and "4-6" in str(ei2.value)


def test_format_value_is_the_engineering_notation_of_lab_ui():
    assert V.format_value(0.5, "1 (power)") == "0.5 (power)" and V.format_value(3.0e-3, "m/s") == "3 mm/s" and V.format_value(1500.0, "Hz") == "1.5 kHz"
    assert V.format_value(True, "1") == "True" and V.format_value(("t1", "t2"), "1") == "t1, t2" and V.format_value("text", "1") == "text"
    assert V.format_value(float("nan"), "Hz") == "NaN" and V.format_value(-2.5, "dB") == "-2.5 dB" and V.format_value(9.81, "m/s^2") == "9.81 m/s^2"
    assert V.format_value((1000.0, 2000.0), "Hz") == "1 kHz, 2 kHz"
    for st in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL", "NOT_EVALUATED", "REFUSED"):
        assert st.replace("_", " ") in V.derived_chip(st)


@pytest.mark.parametrize("scale", ["scaled_educational", "lab_class_example"])
def test_present_spec_only_changes_the_widget_kind_and_three_pinned_units(scale):
    st = L.default_state(scale)
    seen = {}
    for blk in V.BLOCKS_B:
        for s in CB.controls(blk, st):
            p = V.present_spec(s)
            tail = s.path.rsplit(".", 1)[-1]
            assert p.path == s.path and p.lo == s.lo and p.hi == s.hi and p.tooltip == s.tooltip and p.invalidates_integrated == s.invalidates_integrated and p.fmcw == s.fmcw
            if s.slider and s.kind == "float":
                assert p.widget == "slider"
            else:
                assert p.widget == s.widget
            if tail in ("range_m", "osc_frequency_hz", "velocity_mps", "iq_dc_offset_i_v", "iq_dc_offset_q_v"):
                assert p.scale == 1.0 and p.display_unit == {"range_m": "m", "osc_frequency_hz": "Hz", "velocity_mps": "m/s"}.get(tail, "V")
                seen[tail] = p
            else:
                assert p.display_unit == s.display_unit and p.scale == s.scale
            if s.kind in ("float", "int") and p.display_unit:                                                   # F06: the unit is shown ONCE (the unit label beside the widget), never also in the label
                assert "[" not in p.label and p.label_px >= min(int(V.LABEL_CHAR_PX * len(p.label)) + 11, V.LABEL_PX_MAX), (p.path, p.label, p.label_px)   # and the label column is wide enough for the name
            if not s.slider and tail not in ("range_m", "osc_frequency_hz", "velocity_mps"):
                assert dataclasses.replace(p, label=s.label, label_px=s.label_px) == s                          # nothing else changes: only the label text (unit) and its column width
    assert set(seen) == {"range_m", "osc_frequency_hz", "velocity_mps", "iq_dc_offset_i_v", "iq_dc_offset_q_v"}
    # every slider rail contains the default value in its own unit (no rail of volts next to a value in kilovolts)
    w = World(scale, start=False)
    for path, row in w.ctrl.rows.items():
        if hasattr(row.widget, "min"):
            assert row.widget.min <= row.widget.value <= row.widget.max, path
