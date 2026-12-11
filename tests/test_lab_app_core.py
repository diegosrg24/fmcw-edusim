"""A2a - the SHELL (fmcwsim/lab_app.py) with the REAL nine scope panels in-process (manual debouncer: `settle()` runs the pending automatic updates exactly as the quiet window
would): the navigation, ONE shared state / controller / runner / registry / target editor, the shared controls kept in step in every scope, a change in block 1 reaching blocks
2-9 (hashes, recomputation set, arrays against an INDEPENDENT run, closed forms), STALE indicators, isolated versus integrated, 'run' blocks, Run all, the global reset / presets,
the 0.2 Hz reference experiments (CW, sawtooth, triangle, SFCW), add / remove / disable a target, refusals, the status strip, the degradation message.
Oracles: an independent ChainRunner on the same LabState (SHA-256 of every array; deterministic, so equality is exact), lab_core.invalidated_blocks / changed_blocks,
closed forms (S = B / T_c, P = A^2 / (2 R)), the preset's own oscillation parameters. SYNTHETIC."""
import dataclasses
import re

import numpy as np
import pytest

from test_lab_app_common import make_app, oracle_run, reset_app, cold, sha, plain, rel, block_array_hashes
from fmcwsim import lab_app as A
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_a as CA
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U


@pytest.fixture(scope="module")
def app():
    return make_app()


@pytest.fixture()
def a(app):
    reset_app(app)
    return app


def compute_events(app, since):
    return [e[1] for e in app.all_events[since:] if e[0] == "compute"]


def refusal(fn, *args, **kw):
    with pytest.raises(L.LabRefusal) as e:
        fn(*args, **kw)
    return e.value


def widgets_of(app, path):
    """Every widget (owner rows, A / B rows and C mirror rows) that shows the field `path`: [(block, row)]."""
    out = []
    for blk, p in app.panels.items():
        rows = getattr(p, "rows", None) or getattr(p, "control_rows", None) or {}
        if path in rows:
            out.append((blk, rows[path]))
    return out


# ---------------------------------------------------------------------------------------------------------------- structure
def test_eleven_tabs_nine_scopes_then_the_oscilloscope_and_the_experiments(app):
    t = app.tabs
    titles = [t.get_title(i) for i in range(len(t.children))]
    assert titles == ["1 Generation", "2 Transmission", "3 Propagation", "4 Targets", "5 Reception", "6 Mixer + I/Q", "7 IF filters", "8 ADC", "9 Digital proc.", "Oscilloscope", "Experiments"]
    assert titles == [A.APP_TAB_TITLES[b] for b in L.BLOCKS] + ["Oscilloscope", "Experiments"]
    assert list(app.panels) == list(L.BLOCKS) and [c for c in t.children[:9]] == [app.panels[b].widget for b in L.BLOCKS]
    assert t.children[9] is app.osc_panel.widget and t.children[10] is app.session_panel.widget
    assert U.tag_class("app:tabs") in t._dom_classes


def test_one_state_one_controller_one_runner_one_registry_and_one_target_editor(app):
    assert all(getattr(p, "controller", None) is app.ctrl or getattr(p, "ctrl", None) is app.ctrl for p in app.panels.values())
    assert app.ctrl.store is app.store and app.ctrl.registry is app.registry and app.osc.registry is app.registry and app.session.controller is app.ctrl
    assert all(getattr(p, "runner", None) is app.runner for p in app.panels.values() if getattr(p, "runner", None) is not None)
    assert app.ctrl.chain_runner is app.runner
    tables = [w for w in U.walk(app.widget) if getattr(w, "_lab_tag", None) == "targets-table"]
    assert len(tables) == 1 and app.targets is app.panels["B4"].targets
    assert [w for w in U.walk(app.widget) if getattr(w, "_lab_tag", None) == "ctl:mode"].__len__() == 1       # one mode switch (the panels were built without their own)


def test_the_global_controls_exist(app):
    for t in ("ctl:mode", "ctl:scale", "app:run-all", "reset-button", "preset-dropdown", "preset-load", "app:ref-cw", "app:ref-sawtooth", "app:ref-triangle", "app:ref-sfcw", "app:ref-run",
              "app:summary", "app:change", "app:cost", "app:status", "app:root", "app:header", "app:footer", "app:mode-note") + tuple(f"app:block:{b}" for b in L.BLOCKS):
        assert app.ctrl.widget_by_tag(t) is not None, t
    assert plain(app.footer.value).startswith("SYNTHETIC") and "PENDING" in app.footer.value


def test_every_scope_tab_selection_shows_that_scope_and_hides_the_others(a):
    for i, b in enumerate(L.BLOCKS):
        a.select_scope(b)
        assert a.tabs.selected_index == i and a.ctrl._active_blocks == frozenset({b})
        for other, p in a.panels.items():
            views = U.panel_figure_views(p)
            assert (any(v.active for v in views) if other == b else not any(v.active for v in views)), (b, other)
    a.select_scope("osc")
    assert a.ctrl._active_blocks == frozenset() and a.osc_panel._visible is True and a.session_panel.cmp_view._suspended is True
    a.select_scope("session")
    assert a.session_panel.cmp_view._suspended is False and a.osc_panel._visible is False
    a.select_scope("B1")
    assert refusal(a.select_scope, "B10").parameter == "block"


def test_a_hidden_scope_is_not_repainted_by_an_edit_and_is_drawn_once_when_shown(a):
    a.select_scope("B1")
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 1.05)
    a.settle()
    hidden = [v for b, p in a.panels.items() if b != "B1" for v in U.panel_figure_views(p) if v.spec is not None and v._dirty]
    assert hidden and all(not v.active for v in hidden)
    n0 = sum(v.renders for v in hidden)
    a.select_scope("B5")
    a.settle()
    shown = [v for v in U.panel_figure_views(a.panels["B5"]) if v.spec is not None]
    assert shown and all(not v._dirty for v in shown if v.active)
    assert sum(v.renders for v in hidden) >= n0                              # the figures of B5 were painted when it was shown; others stay pending


# ---------------------------------------------------------------------------------------------------------------- shared controls
# C2a: rcs_m2 and motion are no longer shown by two scopes (scope 3 removed its duplicate widgets: read-only linked rows; scope 4 owns them), so they cannot be cases of this test;
# the target angles (scope 2 and scope 4, the same control) replace them
@pytest.mark.parametrize("path,newv", [("targets[t1].range_m", 1.1), ("targets[t1].azimuth_deg", 7.5), ("targets[t1].elevation_deg", -2.5), ("tx.a_in_v", 0.02), ("mixer.noise_seed", 7)])
def test_a_field_shown_by_two_scopes_is_kept_in_step_from_either_widget(a, path, newv):
    ws = widgets_of(a, path)
    assert len(ws) >= 2, path
    for editor_index in range(len(ws)):
        a.reset()
        a.settle()
        ws = widgets_of(a, path)
        blk, row = ws[editor_index]
        want = newv if isinstance(newv, str) else (newv + editor_index if isinstance(newv, int) else newv * (1.0 + 0.1 * editor_index))
        row.widget.value = row.to_widget(want)                               # the user edits the widget of scope `blk`
        cur = L.get_field(a.store.state, path)
        assert cur == pytest.approx(want, rel=1e-12) if isinstance(want, float) else cur == want, (path, blk)
        for blk2, row2 in widgets_of(a, path):                               # ... and EVERY widget that shows the field shows the new state value
            assert row2.widget.value == pytest.approx(row2.to_widget(cur), rel=1e-9) if isinstance(cur, float) else row2.widget.value == row2.to_widget(cur), (path, blk, blk2)
        a.settle()


def test_the_record_fields_of_scopes_7_8_9_are_one_field(a):
    ws = widgets_of(a, "record.fs_hz")
    assert {b for b, _ in ws} == {"B7", "B8", "B9"} and sum(type(r).__name__ == "MirrorRow" for _, r in ws) == 2
    blk, row = next((b, r) for b, r in ws if type(r).__name__ == "MirrorRow")
    fs0 = a.store.state.record.fs_hz
    row.widget.value = row.to_widget(fs0)                                    # unchanged value: nothing happens
    assert a.store.state.record.fs_hz == fs0
    assert all(r.widget.value == r.to_widget(fs0) for _, r in ws)


def test_adding_a_target_creates_its_rows_in_every_scope_that_shows_targets(a):
    a.targets.add()
    a.settle()
    assert [t.id for t in a.store.state.targets.targets] == ["t1", "t2"]
    assert widgets_of(a, "targets[t2].range_m") and any(b == "B3" for b, _ in widgets_of(a, "targets[t2].range_m"))          # scope 3 (distance, motion and reflection of every target)
    assert any(b == "B2" for b, _ in widgets_of(a, "targets[t2].azimuth_deg"))                                              # scope 2 (orientation of every target)
    assert a.targets.row("t2")["fields"]["range_m"] is a.ctrl.rows["targets[t2].range_m"]                                    # scope 4: the one target editor
    row = a.targets.row("t2")["fields"]["range_m"]
    row.widget.value = row.to_widget(1.7)                                                                                    # edited in scope 4 ...
    assert a.store.state.targets.by_id("t2").range_m == pytest.approx(1.7, rel=1e-12)
    for b, r in widgets_of(a, "targets[t2].range_m"):                                                                        # ... shown in scope 3
        assert r.widget.value == pytest.approx(r.to_widget(1.7), rel=1e-9), b
    a.targets.remove("t2")
    a.settle()
    assert [t.id for t in a.store.state.targets.targets] == ["t1"]
    assert widgets_of(a, "targets[t2].range_m") == [] and "targets[t2].range_m" not in a.ctrl.rows


# ---------------------------------------------------------------------------------------------------------------- dependency-aware recomputation
def test_a_change_in_block_1_reaches_blocks_2_to_9_with_the_independent_arrays(a):
    st0 = a.store.state
    old = {b: a.ctrl.result(b) for b in L.BLOCKS}
    n0 = len(a.all_events)
    a.store.set("generator.bandwidth_hz", st0.generator.bandwidth_hz * 1.2)
    st1 = a.store.state
    changed = L.changed_blocks(st0, st1)
    assert changed == L.BLOCKS                                               # integrated: the whole chain is made obsolete
    assert {b: a.ctrl.block_status(b) for b in L.BLOCKS} == {b: "STALE" for b in L.BLOCKS}       # at once, before any recomputation
    for b in L.BLOCKS:
        assert a.ctrl.result(b) is None                                      # an obsolete result is never returned as current
        assert a.ctrl.bars[b].badge.value.count("STALE") >= 1 and "STALE" in plain(a.chips[b].value)
    sm = plain(a.summary_html.value)
    assert "stale B1, B2, B3, B4, B5, B6, B7, B8, B9" in sm
    assert 'data-role="obsolete">' + ", ".join(L.BLOCKS) + "<" in a.change_html.value
    a.settle()
    assert {b: a.ctrl.block_status(b) for b in L.BLOCKS} == {b: "CURRENT" for b in L.BLOCKS}
    ev = compute_events(a, n0)
    assert ev == list(L.BLOCKS)                                              # every block once, in chain order (the panels share the runner)
    ref = oracle_run(st1)
    for b in L.BLOCKS:
        new = a.ctrl.result(b)
        assert new is not old[b] and block_array_hashes(new) == block_array_hashes(ref[b]), b
    changed_vs_old = [b for b in L.BLOCKS if block_array_hashes(a.ctrl.result(b)) != block_array_hashes(old[b])]
    assert set(changed_vs_old) >= {"B1", "B2", "B3", "B6", "B8", "B9"}     # the arrays of the downstream blocks really moved (B7 holds no arrays of its own here)
    g, B, Tc = st1.generator, st1.generator.bandwidth_hz, st1.generator.chirp_s
    assert rel(a.ctrl.result("B1").derived["slope_hz_per_s"].value, B / Tc) < 1e-12                                # S = B / T_c
    assert rel(a.ctrl.result("B1").derived["f_max_hz"].value, g.f0_hz + B) < 1e-12                                # the law sweeps B
    S = B / Tc
    for blk, f_key, t_key in (("B1", "law_frequency_hz", "law_t_s"), ("B2", "law_frequency_hz", "law_t_s"), ("B3", "tx_frequency_hz", "t_dense_s")):
        arr, tt = a.ctrl.result(blk).arrays[f_key], a.ctrl.result(blk).arrays[t_key]
        dt = float(np.max(np.diff(tt)))
        top = g.f0_hz + B
        assert top - S * dt - 1e-6 <= float(np.max(arr)) <= top + 1e-6, (blk, float(np.max(arr)), top)              # the SAMPLED law reaches f0 + B to within one sample (S dt)


def test_the_plots_of_the_scopes_follow_the_change_and_are_flagged_until_then(a):
    for b in ("B1", "B3", "B5", "B6", "B8", "B9"):
        a.select_scope(b)
        a.settle()
    flags0 = {e.source: e.stale for e in a.registry.entries()}
    assert not any(flags0.values())
    st_before = a.store.state
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 0.8)
    stale_now = {e.block for e in a.registry.entries() if e.stale}
    assert {"B1", "B2", "B3", "B5", "B6", "B8", "B9"} <= stale_now           # every figure that depends on the change carries the STALE flag at once
    views = [v for p in a.panels.values() for v in U.panel_figure_views(p) if v.spec is not None]
    # VAL fix ped-VAL-01: with the IF chain disabled (the default scene) the three analytic IF plots of scope 7 are THEORY PREVIEWS: functions of the IF controls and the sampling rate alone, current
    # whatever the generator does (checked below against the compute layer: the same series before and after the edit)
    previews = {n for n in ("s7_response", "s7_phase_delay", "s7_impulse_step") if a.panels["B7"].slots[n].plot is not None and a.panels["B7"].slots[n].plot.theory_preview}
    assert previews == {"s7_response", "s7_phase_delay", "s7_impulse_step"}
    assert views and all(v.overlay == "STALE" for v in views if v.name != "s4.geometry" and v.name not in previews)     # the geometry map of scope 4 draws the scene only: the generator is not in it
    assert all(v.overlay is None for v in views if v.name in previews)
    from fmcwsim import lab_compute_c as K7
    for n in previews:
        before = K7.plot_data(n, st_before, None)
        after = K7.plot_data(n, a.store.state, None)
        assert before.theory_preview and all(np.array_equal(x.x, y.x) and np.array_equal(x.y, y.y) for x, y in zip(before.series, after.series)) and len(before.series) == len(after.series), n
    assert not next(e for e in a.registry.entries() if e.source == "s4.geometry").stale
    a.settle()
    assert not any(e.stale for e in a.registry.entries()) and all(v.overlay is None for v in views)


def test_isolated_mode_changes_only_the_blocks_lab_core_says_and_integrated_changes_all(a):
    paths = ["generator.bandwidth_hz", "tx.a_in_v", "rx.lna_gain_db", "mixer.lo_amplitude_v", "adc.n_bits"]
    a.store.set("mode", "isolated")
    a.settle()
    a.ctrl.run()
    for path in paths:
        st0 = a.store.state
        old = {b: a.ctrl.cache.get(b, st0).result if a.ctrl.cache.get(b, st0) else None for b in L.BLOCKS}
        v = L.get_field(st0, path)
        new = v * 1.1 if isinstance(v, float) else v + 1
        n0 = len(a.all_events)
        a.store.set(path, new)
        want = L.invalidated_blocks(path, "isolated")
        assert L.changed_blocks(st0, a.store.state) == tuple(b for b in L.BLOCKS if b in want), path
        a.settle()
        ev = set(compute_events(a, n0))
        assert ev <= set(want) and ev == set(L.changed_blocks(st0, a.store.state)), (path, ev, want)
        for b in L.BLOCKS:
            if b not in want:
                assert a.ctrl.block_status(b) == "CURRENT" and a.ctrl.result(b) is old[b], (path, b)        # the same cached result: nothing was recomputed
        assert {b for b in L.BLOCKS if a.ctrl.block_status(b) != "CURRENT"} == set()
    a.store.set("mode", "integrated")
    a.settle()
    st0 = a.store.state
    a.store.set("generator.bandwidth_hz", st0.generator.bandwidth_hz * 1.1)
    assert L.changed_blocks(st0, a.store.state) == L.BLOCKS and a.ctrl.block_status("B9") == "STALE"
    a.settle()


def test_in_isolated_mode_a_block_is_studied_on_the_canonical_upstream(a):
    a.store.set("mode", "isolated")
    a.settle()
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 1.3)
    a.settle()
    b5 = a.ctrl.result("B5")
    assert b5.mode == "isolated" and "CANONICAL" in b5.standard_upstream.upper()
    can = L.canonical_state(a.store.state, "B5")
    assert can.generator.bandwidth_hz != a.store.state.generator.bandwidth_hz                   # the user's generator is not upstream of B5 here
    assert block_array_hashes(b5) == block_array_hashes(oracle_run(a.store.state.with_mode("isolated"))["B5"])
    assert "ISOLATED" in a.mode_note.value and "CANONICAL" in a.mode_note.value


def test_the_block_bars_and_the_cost_classes_are_the_declared_ones(a):
    rep = a.cost_report()
    assert {b: c for b, (c, _) in rep.items()} == {b: L.cost_class(b, a.store.state) for b in L.BLOCKS}
    assert all(est > 0 for _, est in rep.values())
    rows = re.findall(r'<tr data-block="(B\d)">.*?data-role="class">(\w+)<', a.cost_html.value)
    assert dict(rows) == {b: c for b, (c, _) in rep.items()}
    for b in L.BLOCKS:
        assert a.ctrl.bars[b].run_button.description in ("Run", "Update") and ("cost class: <b>" + rep[b][0]) in a.ctrl.bars[b].cost.value


def test_run_blocks_wait_for_run_all_in_chain_order_and_are_never_recomputed_automatically(a):
    """The laboratory-class record (50 000 samples, the 0.2 Hz case) makes B3 ... B9 cost class run; this is the one heavy case of the file (a few seconds), run once."""
    cold(a)
    a.load_preset("ref_sawtooth_iq_single_lab_noif")
    a.settle()
    cls = {b: c for b, (c, _) in a.cost_report().items()}
    assert cls == {b: L.cost_class(b, a.store.state) for b in L.BLOCKS} and cls["B1"] == cls["B2"] == "auto" and all(cls[b] == "run" for b in L.BLOCKS[2:])
    assert a.status_summary()["not_computed"] == list(L.BLOCKS[2:]) and a.status_summary()["current"] == ["B1", "B2"]
    assert a.ctrl.bars["B6"].run_button.description == "Run" and "NOT COMPUTED" in a.ctrl.bars["B6"].badge.value
    n0 = len(a.all_events)
    info = a.run_all()
    assert info["computed"] == L.BLOCKS[2:] and compute_events(a, n0) == list(L.BLOCKS[2:]) and info["status"] == {b: "CURRENT" for b in L.BLOCKS}
    assert "Run all: 7 block(s) computed" in plain(a.ctrl.message.value)
    assert a.run_all()["computed"] == ()                                      # nothing stale: nothing to do
    n1 = len(a.all_events)
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 1.01)
    a.settle()
    assert set(compute_events(a, n1)) == {"B1", "B2"}                          # only the light blocks update by themselves
    st = a.status_summary()
    assert st["stale"] == list(L.BLOCKS[2:]) and st["current"] == ["B1", "B2"] and all(a.ctrl.result(b) is None for b in L.BLOCKS[2:])
    assert "STALE" in a.ctrl.bars["B6"].badge.value and "STALE" in plain(a.chips["B9"].value)
    a.run_all()
    assert a.status_summary()["current"] == list(L.BLOCKS)


def test_a_per_block_run_computes_that_block_and_its_upstream_only(a):
    cold(a)
    a.load_preset("ref_sawtooth_iq_single_lab_noif")
    a.settle()
    a.ctrl.bars["B5"].run_button.click()
    a.settle()
    assert [a.ctrl.block_status(b) for b in L.BLOCKS] == ["CURRENT"] * 5 + ["NOT_COMPUTED"] * 4


def test_global_reset_returns_to_the_default_scene_keeping_the_mode(a):
    a.store.set("mode", "isolated")
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 1.5)
    a.targets.add()
    a.reset()
    a.settle()
    d = A.fitted_default_state("scaled_educational").with_mode("isolated")            # round 6: the default scene (generator view window fitted, VAL ped-VAL-02) is the same everywhere
    assert a.store.state == d and L.block_hashes(a.store.state) == L.block_hashes(d)
    a.store.set("generator.bandwidth_hz", 4400.0)
    a.ctrl.widget_by_tag("reset-button").click()
    assert a.store.state == d
    a.store.set("mode", "integrated")


def test_preset_loading_from_the_dropdown_replaces_the_scene_keeps_the_mode_and_flags_it(a):
    a.store.set("mode", "isolated")
    a.ctrl.widget_by_tag("preset-dropdown").value = "ref_triangle_iq_single_scaled_noif"
    a.ctrl.widget_by_tag("preset-load").click()
    assert a.store.state == L.preset_state("ref_triangle_iq_single_scaled_noif").with_mode("isolated") and a.store.state.generator.kind == "triangle"
    assert "preset ref_triangle_iq_single_scaled_noif loaded" in plain(a.ctrl.message.value)
    assert refusal(a.load_preset, "no such preset").parameter == "preset"
    a.settle()


@pytest.mark.parametrize("kind,wave,route", [("cw", "cw", "cw_displacement"), ("sawtooth", "sawtooth", "fmcw_displacement"), ("triangle", "triangle", "fmcw_displacement"),
                                              ("sfcw", "sfcw", "sfcw_displacement")])
def test_the_reference_buttons_load_the_0p2_hz_experiment_of_each_waveform(a, kind, wave, route):
    a.ref_run.value = False
    a.ref_buttons[kind].click()
    st = a.store.state
    t = st.targets.targets[0]
    assert st == L.preset_state(A.REFERENCE_PRESETS[kind]).with_mode("integrated")
    assert (st.generator.kind, st.dsp.route, st.scale) == (wave, route, "lab_class_example")
    assert (t.motion, t.osc_frequency_hz, t.range_m, t.osc_amplitude_m) == ("oscillating", 0.2, 1.5, 0.003)
    assert "0.2 Hz" in plain(a.ref_message.value) and A.REFERENCE_PRESETS[kind] in plain(a.ref_message.value)
    a.settle()
    cls = {b: c for b, (c, _) in a.cost_report().items()}
    assert cls == {b: L.cost_class(b, st) for b in L.BLOCKS}
    a.ref_run.value = True


@pytest.mark.parametrize("kind", ["cw", "sawtooth", "triangle", "sfcw"])
def test_the_reference_experiments_run_and_the_estimate_recovers_the_oscillation(a, kind):
    """The researcher's 0.2 Hz case, laboratory-class scale (50 000 samples for the chirp / SFCW records: the case is only meaningful at that scale; the Run costs a few seconds)."""
    a.ref_run.value = True
    a.ref_buttons[kind].click()
    a.settle()
    assert a.status_summary()["blocks"] == {b: "CURRENT" for b in L.BLOCKS}, a.status_summary()["reasons"]
    b9 = a.ctrl.result("B9")
    st = a.store.state
    t = st.targets.targets[0]
    f_key = "disp.fit_f_hz" if "disp.fit_f_hz" in b9.derived else next(k for k in b9.derived if k.endswith("fit_f_hz") or k.endswith("fit.f_hz"))
    a_key = f_key.replace("fit_f_hz", "fit_amplitude_m") if "fit_f_hz" in f_key else f_key.replace("f_hz", "amplitude_m")
    assert rel(b9.derived[f_key].value, t.osc_frequency_hz) < 2e-4, (kind, b9.derived[f_key].value)          # EMPIRICAL bound (measured 1e-6 ... 1e-4 on the four references)
    assert rel(b9.derived[a_key].value, t.osc_amplitude_m) < 1e-3, (kind, b9.derived[a_key].value)           # EMPIRICAL bound (measured 3e-6 ... 3e-5)
    ref = oracle_run(st)
    assert block_array_hashes(b9) == block_array_hashes(ref["B9"])
    assert b9.derived[f_key].kind == "estimate"                                # an estimate; the truth is a separate object (never fed to the estimator)
    assert all("truth" not in k for k in b9.derived if k.startswith("disp.fit"))


def test_the_reference_button_with_the_run_box_off_leaves_the_run_blocks_not_computed(a):
    cold(a)
    a.ref_run.value = False
    a.ref_buttons["sawtooth"].click()
    a.settle()
    s = a.status_summary()
    assert s["not_computed"] == list(L.BLOCKS[2:]) and s["current"] == ["B1", "B2"] and "sawtooth" in plain(a.ref_message.value)
    assert refusal(a.load_reference, "square").parameter == "kind"
    a.ref_run.value = True
    a.reset()


# ---------------------------------------------------------------------------------------------------------------- targets
def test_add_remove_and_disable_a_target_changes_every_dependent_scope(a):
    cold(a)
    a.ctrl.run()
    a.settle()
    st0 = a.store.state
    r0 = {b: a.ctrl.result(b) for b in L.BLOCKS}
    n0 = len(a.all_events)
    a.targets.add()
    a.settle()
    st1 = a.store.state
    assert len(st1.targets.targets) == 2
    # the blocks that must be recomputed: those whose lab_core hash moved, plus the blocks of scopes 1-3 whose RESULT reads a coupling the hash misses (A1a_compute finding G1: scope 2
    # builds its scene from the enabled targets); the scope panels' caches honour `lab_compute_a.coupling_key`
    want = set(L.changed_blocks(st0, st1)) | {b for b in ("B1", "B2", "B3") if CA.coupling_key(b, st0) != CA.coupling_key(b, st1)}
    assert "B1" not in want and {"B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"} <= want
    heavy = {b for b in want if L.cost_class(b, st1) == "run"}                # a second target makes the estimated cost of the last block exceed the automatic budget
    assert heavy == {"B9"} and set(compute_events(a, n0)) == want - heavy
    assert a.ctrl.block_status("B9") == "STALE" and a.status_summary()["stale"] == ["B9"]            # a run block waits for Run (never recomputed by itself, never shown as current)
    a.run_all()
    assert a.ctrl.result("B1") is r0["B1"]                                    # the generator is untouched: the cached result is reused
    ref = oracle_run(st1)
    for b in L.BLOCKS:
        assert block_array_hashes(a.ctrl.result(b)) == block_array_hashes(ref[b]), b
    for b in ("B3", "B4", "B5", "B6", "B8", "B9"):
        assert block_array_hashes(a.ctrl.result(b)) != block_array_hashes(r0[b]), b           # every dependent scope really changed
    assert a.ctrl.result("B4").derived["n_targets"].value == 2 and a.ctrl.result("B3").derived["n_targets"].value == 2
    assert a.ctrl.result("B4").arrays["echo_amplitudes"].shape[0] == 2 and "t2.range_mean_m" in a.ctrl.result("B4").derived
    r2 = {b: a.ctrl.result(b) for b in L.BLOCKS}
    # disable the new target: the scene is the one of one enabled target again and the cached results of that configuration come back
    row = a.panels["B4"].rows["targets[t2].enabled"] if "targets[t2].enabled" in a.panels["B4"].rows else a.ctrl.rows["targets[t2].enabled"]
    row.widget.value = False
    a.settle()
    a.run_all()
    assert [t.id for t in a.store.state.targets.enabled] == ["t1"] and a.ctrl.result("B4").derived["n_targets"].value == 1
    ref1 = oracle_run(a.store.state)
    for b in ("B3", "B5", "B6", "B8", "B9"):
        assert block_array_hashes(a.ctrl.result(b)) == block_array_hashes(ref1[b]), b
    assert block_array_hashes(a.ctrl.result("B9")) == block_array_hashes(r0["B9"])
    a.ctrl.rows["targets[t2].enabled"].widget.value = True
    a.settle()
    a.run_all()
    assert a.ctrl.result("B4").derived["n_targets"].value == 2
    a.targets.remove("t2")
    a.settle()
    a.run_all()
    assert len(a.store.state.targets.targets) == 1 and a.store.state == st0
    for b in L.BLOCKS:
        assert block_array_hashes(a.ctrl.result(b)) == block_array_hashes(r0[b]), b


def test_the_last_target_cannot_be_removed_and_the_refusal_is_shown(a):
    a.targets.remove("t1")
    assert len(a.store.state.targets.targets) == 1 and "REFUSED" in plain(a.targets.message.value)


def test_a_target_edit_in_scope_4_reaches_the_estimate_of_scope_9(a):
    """The mechanical amplitude set in the target list is what the displacement fit of scope 9 recovers (closed form: the fitted amplitude equals the set one)."""
    st = a.store.state
    t = st.targets.targets[0]
    a.ctrl.rows["targets[t1].osc_amplitude_m"].widget.value = a.ctrl.rows["targets[t1].osc_amplitude_m"].to_widget(0.02)
    a.settle()
    b9 = a.ctrl.result("B9")
    assert rel(b9.derived["disp.fit_amplitude_m"].value, 0.02) < 5e-3, b9.derived["disp.fit_amplitude_m"].value        # EMPIRICAL: measured 1e-4 at the default record (the record covers 5 periods)
    assert rel(b9.derived["disp.fit_f_hz"].value, t.osc_frequency_hz) < 5e-3


# ---------------------------------------------------------------------------------------------------------------- status, refusals, degradation
def test_the_status_strip_reports_mode_scale_hash_stale_refused_and_running(a):
    s = a.status_summary()
    assert s["mode"] == "integrated" and s["scale"] == "scaled_educational" and s["config_hash"] == a.config_hash() and len(s["config_hash"]) == 64
    sm = plain(a.summary_html.value)
    assert "mode integrated" in sm and "scene scale scaled_educational" in sm and f"configuration {s['config_hash'][:12]}" in sm and "stale none" in sm and "refused / blocked none" in sm
    assert "record 20090 samples at 8 kHz" in sm
    for b in L.BLOCKS:
        assert f'data-block="{b}" data-status="CURRENT"' in a.chips[b].value
    st_before = a.store.state
    a.store.set("rx.lna_gain_db", a.store.state.rx.lna_gain_db + 1.0)
    s2 = a.status_summary()
    assert s2["config_hash"] != s["config_hash"] and set(s2["stale"]) == set(L.changed_blocks(st_before, a.store.state)) and "B5" in s2["stale"] and "B1" not in s2["stale"]
    assert s2["last_change"]["paths"] == ("rx.lna_gain_db",) and "B5" in s2["last_change"]["changed"]
    a.settle()


def test_a_refused_configuration_is_shown_with_the_named_parameter_downstream_not_evaluated(a):
    a.store.set("propagation.delay_model", "first_order")
    a.settle()
    s = a.status_summary()
    # VAL fix sci-VAL-02: the delay model is read by the propagation block only: scopes 1 and 2 (the transmitter never reads it) are untouched, B3 owns the refusal, B4 ... B9 are blocked by it
    assert s["blocks"]["B1"] == "CURRENT" and s["blocks"]["B2"] == "CURRENT" and s["blocks"]["B3"] == "REFUSED" and all(s["blocks"][b] == "NOT_EVALUATED" for b in L.BLOCKS[3:])
    assert "delay_model" in s["reasons"]["B3"] and all("upstream B3 is REFUSED" in s["reasons"][b] for b in L.BLOCKS[3:])
    assert s["refused"] == list(L.BLOCKS[2:])
    sm = plain(a.summary_html.value)
    assert "refused / blocked B3, B4, B5, B6, B7, B8, B9" in sm
    assert 'data-block="B3" data-status="REFUSED"' in a.chips["B3"].value and "delay_model" in plain(a.chips["B3"].value)
    assert all(a.ctrl.result(b) is None for b in L.BLOCKS[2:])
    a.store.set("propagation.delay_model", "exact")
    a.settle()
    assert a.status_summary()["refused"] == []


def test_run_all_with_a_refused_chain_reports_what_is_not_current(a):
    a.store.set("propagation.delay_model", "first_order")
    a.settle()
    info = a.run_all()
    assert info["status"]["B3"] == "REFUSED" and "REFUSED" in plain(a.ctrl.message.value) and "B3 REFUSED" in plain(a.ctrl.message.value)
    a.store.set("propagation.delay_model", "exact")
    a.settle()


def test_an_edit_made_while_scope_9_computes_waits_for_it_so_the_estimator_guard_never_refuses_another_block(a):
    """MEASURED race (real frontend): the estimator-rule guard of scope 9 replaces motion_scene.ground_truth module-wide while it computes; an edit on another thread that reached a
    block meanwhile saw "ground truth requested while an estimator is running". The app serialises state changes and computations under one lock: the edit waits for the guard window."""
    import contextlib
    import threading
    from fmcwsim import lab_chain as CH
    from fmcwsim import motion_scene as MS
    inside, release, done = threading.Event(), threading.Event(), threading.Event()
    seen = {}
    orig_guard = CH._no_truth

    @contextlib.contextmanager
    def held_guard():
        with orig_guard():
            seen["inside"] = MS.ground_truth.__name__                       # the guard is installed ...
            inside.set()
            release.wait(60)                                                # ... and the estimator "keeps running"
            yield
    st0 = a.store.state
    cold(a)
    CH._no_truth = held_guard
    try:
        t1 = threading.Thread(target=lambda: a.ctrl.run("B9"))
        t1.start()
        assert inside.wait(120) and seen["inside"] == "_refused"
        t2 = threading.Thread(target=lambda: (a.store.set("rx.lna_gain_db", a.store.state.rx.lna_gain_db + 1.0), done.set()))
        t2.start()
        assert not done.wait(1.0) and a.store.state.rx.lna_gain_db == st0.rx.lna_gain_db        # the edit is queued behind the computation: it did not interleave with the guard window
        release.set()
        t1.join(120)
        assert done.wait(120)
        t2.join(60)
    finally:
        CH._no_truth = orig_guard
        release.set()
    assert MS.ground_truth.__name__ == "ground_truth"                        # the module function is restored: nothing leaked
    assert a.store.state.rx.lna_gain_db == st0.rx.lna_gain_db + 1.0
    a.settle()
    a.run_all()
    assert a.status_summary()["refused"] == [] and a.status_summary()["stale"] == []


def test_only_ipywidgets_7_7_classes_are_used_by_the_three_modules():
    """The classes of the ipywidgets 7.7 API that the laboratory may use (an INDEPENDENT list); real Colab with 7.7.1 itself is PENDING (not testable here)."""
    import re
    from pathlib import Path
    api_77 = {"Accordion", "Button", "Checkbox", "Dropdown", "FloatLogSlider", "FloatSlider", "FloatText", "HBox", "HTML", "HTMLMath", "Image", "IntRangeSlider", "IntSlider", "IntText", "Label", "Layout",
              "Tab", "Text", "Textarea", "ToggleButtons", "VBox", "Output", "Widget"}            # Widget: the base class whose open / _send the pacer wraps (exists in 7.7 and 8.x)
    import ipywidgets
    for mod in ("lab_app", "lab_oscilloscope", "lab_session"):
        src = (Path(A.__file__).parent / f"{mod}.py").read_text(encoding="utf-8")
        used = set(re.findall(r"\bW\.([A-Z][A-Za-z0-9]+)\b", src))
        assert used <= api_77, (mod, sorted(used - api_77))
        assert all(hasattr(ipywidgets, c) for c in used)
    assert {"Textarea", "ToggleButtons", "Dropdown", "Button", "Checkbox", "HTMLMath"} <= api_77


def test_the_private_members_of_lab_ui_that_the_shell_uses_exist():
    """lab_app reads three members of lab_ui that are not public (named in DECISIONS_PENDING): a rename there must fail HERE, by name."""
    for name in ("_refresh_control", "_status_text", "_refresh_block", "_set_widget", "_compute", "_flush_auto"):
        assert callable(getattr(U.LabController, name)), name
    assert hasattr(U.LabController, "block_cost") and hasattr(U.LabController, "widget_by_tag") and hasattr(U.LabController, "scope_tabs")
    import fmcwsim.lab_view_a as VA
    assert hasattr(VA.UI_LOCK, "acquire") and hasattr(VA.UI_LOCK, "release")


def test_clutter_is_refused_by_name_and_nothing_downstream_is_evaluated(a):
    assert "propagation.clutter" in L.field_paths(a.store.state)
    a.store.set("propagation.clutter", "requested")
    a.settle()
    s = a.status_summary()
    assert s["blocks"]["B3"] == "REFUSED" and "clutter" in s["reasons"]["B3"].lower() and "DEFERRED" in s["reasons"]["B3"]
    assert all(s["blocks"][b] == "NOT_EVALUATED" for b in L.BLOCKS[3:]) and a.ctrl.result("B3") is None
    assert "propagation.clutter" in a.ctrl.rows or any("clutter" in p for p in (a.panels["B3"].rows if hasattr(a.panels["B3"], "rows") else {}))
    a.store.set("propagation.clutter", "none")
    a.settle()
    assert a.status_summary()["refused"] == []


def test_show_degrades_to_a_message_when_widgets_cannot_be_shown(a, monkeypatch):
    shown = []
    import IPython.display as ID
    monkeypatch.setattr(ID, "display", lambda *args, **kw: shown.append((args, kw)))
    a.env = U.check_environment(versions={"ipywidgets": "6.0.0", "numpy": "2.5.4", "scipy": "1.16", "matplotlib": "3.11"})
    assert a.env.level == "DISABLED" and not a.env.usable
    assert a.show() is None
    assert shown and "cannot be shown" in str(shown[0][0][0].data) and "6.0.0" in str(shown[0][0][0].data)
    a.env = U.check_environment()
    shown.clear()
    assert a.show() is None and shown and "application/vnd.jupyter.widget-view+json" in shown[0][0][0]


def test_the_app_module_has_no_numerical_engine_code_and_uses_only_the_lab_layers():
    import ast
    from pathlib import Path
    for mod in (A, __import__("fmcwsim.lab_oscilloscope", fromlist=["x"]), __import__("fmcwsim.lab_session", fromlist=["x"])):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not ({"fft", "ifft", "lfilter", "filtfilt", "convolve", "correlate", "polyfit", "lstsq", "hilbert", "welch", "stft", "cwt", "unwrap"} & names), mod.__name__
        assert not ({"ground_truth", "truth_of", "TruthOut", "estimators"} & names) and "import estimators" not in src, mod.__name__
        imported = {(n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) and n.level == 0 else ("rel:" + (n.module or "")) if isinstance(n, ast.ImportFrom) else n.names[0].name.split(".")[0]
                    for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))}
        allowed_rel = {"rel:" + m for m in ("", "lab_chain", "lab_core", "lab_oscilloscope", "lab_session", "lab_ui", "lab_view_a", "lab_view_b", "lab_view_c", "provenance")}
        assert {i for i in imported if i.startswith("rel:")} <= allowed_rel, (mod.__name__, imported)
        assert {i for i in imported if not i.startswith("rel:")} <= {"__future__", "base64", "functools", "hashlib", "json", "math", "sys", "time", "numpy", "ipywidgets", "types", "dataclasses", "pathlib", "google", "os", "contextlib", "IPython", "io"}      # os / contextlib / IPython: the widget pacing (environment variable, kernel detection); io: the PNG byte buffer of the oscilloscope figure (a stale whitelist at the A2b commit: the test failed before the VAL fix pass), (mod.__name__, imported)
