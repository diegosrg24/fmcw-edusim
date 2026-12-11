"""A1c_view - the scope panels (fmcwsim/lab_view_c.py: ScopePanel7 / 8 / 9) driven through their REAL ipywidgets objects in-process (manual debouncer, no kernel): the controls are the
compute layer's registry and every one changes the intended LabState field; a change invalidates exactly the blocks lab_core says and the stale indicator appears; the debounced
recomputation and the explicit Run produce the plots, derived quantities and validity predicates that an INDEPENDENT run through lab_chain / lab_compute_c gives; view options never
invalidate; unsupported combinations are disabled / flagged with the reason; mirrored shared controls; trace registry; plot texts; cost classes. Oracles: the compute layer called
directly on an independent ChainRunner, lab_core, closed forms. SYNTHETIC."""
import dataclasses
import html as _html
import re

import numpy as np
import pytest

import test_lab_view_c_common as H
from test_lab_view_c_common import C, K, L, T, U, V

SCOPES = ("S7", "S8", "S9")


# ============================================================================================================ fixtures
@pytest.fixture(scope="module")
def lab7():
    return H.make_lab("S7")


@pytest.fixture(scope="module")
def lab8():
    return H.make_lab("S8")


@pytest.fixture(scope="module")
def lab9():
    return H.make_lab("S9", H.preset(H.SAW))                   # full record, cost class 'run': Run is pressed once by make_lab


def restore(lab, state):
    """Return to a configuration (a cache hit: nothing is recomputed) and settle."""
    lab.store.replace(state)
    lab.settle()


def renders(p):
    return sum(1 for e in p.events if e[0] == "render")


# ============================================================================================================ the registry of controls
@pytest.mark.parametrize("scope", SCOPES)
def test_controls_plots_texts_and_view_rows_are_the_compute_and_text_layers(scope):
    lab = H.make_lab(scope, H.preset(H.SAW) if scope == "S9" else None, start=False)
    p = lab.panel
    specs = K.controls(scope, lab.store.state)
    assert set(p.control_paths) == {s.path for s in specs} and len(p.control_paths) == len(specs)
    for s in specs:
        row = p.control_rows[s.path]
        assert isinstance(row, U.ControlRow) and row is lab.ctrl.rows[s.path]
        assert row.spec.fmcw and row.spec.tooltip and row.spec.block in ("B7", "B8", "B9", "record")
        cur = L.get_field(lab.store.state, s.path)
        if row.kind_widget in ("float", "int", "slider", "logslider", "text") and cur is not None:
            assert row.widget.value == pytest.approx(row.to_widget(cur), rel=1e-12), s.path
        elif row.kind_widget in ("dropdown", "toggle_buttons", "checkbox"):
            assert row.widget.value == cur, s.path
    assert {r.name for r in p.view_rows.values()} == {s.path.split(".", 1)[1] for s in K.view_controls(scope)}
    assert set(p.slots) == set(K.plot_ids(scope)) == set(T.plot_ids(scope)) and tuple(p.plot_ids) == K.plot_ids(scope)
    for pid, slot in p.slots.items():
        assert slot.text is T.plot_text(pid) and slot.explain._lab_tag == f"plot-text:{pid}" and slot.explain.selected_index is None
        # a Run button exists for a plot of declared cost class 'run' and for the two STFT plots that become expensive with their options (hidden until the plot says NEEDS_RUN)
        assert slot.cost == K.plot_cost(pid) and (slot.run_button is not None) == (slot.cost == "run" or pid in K.CONDITIONAL_RUN_PLOTS) == slot.run_capable
        if slot.cost != "run" and slot.run_button is not None:
            assert slot.run_box.layout.display == "none"
        assert slot.view.name == pid and slot.view.block == p.block
    offered = K.offered_plots(scope, p.effective_state())          # a tab exists for exactly the plots the configuration can produce, in the compute layer's order
    assert p.tab_ids == tuple(x for x in p.plot_ids if offered[x][0]) and len(p.tabs.children) == len(p.tab_ids)
    assert [p.tabs.get_title(i) for i in range(len(p.tab_ids))] == [V.TAB_TITLES[x] for x in p.tab_ids]
    assert p.header._lab_tag == f"scope:{scope}" and p.text is T.scope_text(scope)
    assert lab.ctrl.bars[p.block] is p.bar and p.block == K.SCOPE_BLOCK[scope]
    assert U.find_tagged(p.widget, f"scope:{scope}:tabs") is p.tabs and U.find_tagged(p.widget, f"scope:{scope}:derived") is p.derived_box


def test_the_scope_header_opens_collapsed_with_the_question_and_every_plot_has_its_seven_items(lab7):
    p = lab7.panel
    top = U.find_tagged(p.widget, "scope:S7:top")
    q = T.SCOPE_7.question if isinstance(T.SCOPE_7.question, str) else " ".join(T.SCOPE_7.question)
    assert _html.escape(q, quote=False) in top.value
    acc = U.find_tagged(p.widget, "scope:S7:sections")
    assert acc.selected_index is None and len(acc.children) >= 8
    for pid, slot in p.slots.items():
        body = slot.explain.children[0].value
        for item in ("1. Scientific question", "2. Axes and units", "3. Amplitude / colour meaning", "4. Calculation method and assumptions", "5. Physical patterns and their interpretation",
                     "6. Numerical or physical artifacts", "7. Valid and unsupported conclusions"):
            assert item in body, (pid, item)


@pytest.mark.parametrize("scope", SCOPES)
def test_first_view_is_not_overloaded_one_theory_bar_one_display_bar_and_a_meaningful_first_tab(scope):
    """finding ped-A1c-m11: the header holds ONE collapsed 'Theory' bar (the 15-19 sections nested in it, none lost) and the view settings ONE 'Display options' bar."""
    lab = H.make_lab(scope, H.preset(H.SAW) if scope == "S9" else None, start=False)
    p = lab.panel
    head_children = p.header.children
    assert len(head_children) == 2 and head_children[1] is p.theory and len(p.theory.children) == 1 and p.theory.selected_index is None
    assert p.theory.get_title(0).startswith("Theory of this scope") and U.find_tagged(p.widget, f"scope:{scope}:theory") is p.theory
    sections = U.find_tagged(p.widget, f"scope:{scope}:sections")
    assert p.theory.children[0] is sections and sections.selected_index is None
    titles = [sections.get_title(i) for i in range(len(sections.children))]
    sec = U.scope_section_html(p.text)
    assert [t for t, body in sec.items() if body and body != "<ul></ul>"] == titles[:len(titles) - len(p.text.derivations)]        # nothing was dropped by the nesting
    assert titles[len(titles) - len(p.text.derivations):] == ["Derivation: " + d.title for d in p.text.derivations]
    assert len(p.view_acc.children) == 1 and p.view_acc.selected_index is None and p.view_acc.get_title(0).startswith("Display options")
    inner = p.view_acc.children[0].children
    assert {id(r.box) for r in p.view_rows.values()} <= {id(w) for w in inner}                                                    # every view control is inside the single bar
    first = p.initial_plot()
    assert p.tab_ids[p.tabs.selected_index] == first and p.slots[first].active and not any(s.active for pid, s in p.slots.items() if pid != first)


@pytest.mark.parametrize("name, expected", [(H.SAW, "s9_range_profile"), (H.TRI, "s9_range_profile"), (H.SFI, "s9_range_profile"), (H.CWI, "s9_displacement")])
def test_scope_9_opens_on_the_result_of_the_waveform_not_on_the_raw_matrix(name, expected):
    st = H.preset(name)
    lab = V.ScopeLab("S9", state=st, backend="manual", runner=H.SHARED)
    p = lab.panel
    assert K.plot_availability(expected, st)[0] and p.initial_plot() == expected and p.tab_ids[p.tabs.selected_index] == expected
    assert p.plot_ids[0] == "s9_matrix" and p.tabs.get_title(p.tabs.selected_index) != "Matrix"                                   # the compute layer's order is unchanged
    # a route that cannot produce the preferred plot falls back to the first AVAILABLE plot, never to an unavailable tab
    none = L.set_fields(st, [("dsp.route", "none")])
    p2 = V.ScopeLab("S9", state=none, backend="manual", runner=H.SHARED).panel
    av = [pid for pid in p2.plot_ids if K.plot_availability(pid, none)[0]]
    assert p2.initial_plot() == (av[0] if av else p2.plot_ids[0])
    assert V.ScopePanel7.initial_plot is V.ScopePanel.initial_plot and V.ScopePanel8.initial_plot is V.ScopePanel.initial_plot          # scopes 7 and 8 keep their first plot


# ============================================================================================================ every control changes the intended field
# the new (state) value of every control of the compute layer's registry; dict order matters (a field that switches the others off comes last)
S7_NEW = {"if_chain.hpf_enabled": True, "if_chain.hpf_family": "bessel", "if_chain.hpf_order": 2, "if_chain.hpf_fc_hz": 20.0, "if_chain.lpf_family": "chebyshev1", "if_chain.lpf_order": 3,
          "if_chain.lpf_fc_hz": 2500.0, "if_chain.lpf_ripple_db": 0.5, "if_chain.gain_v": 2.0, "if_chain.initial_state": "periodic", "if_chain.period_s": 0.5, "if_chain.noise": "exclude",
          "if_chain.e_n_v_per_sqrt_hz": 1e-8, "if_chain.oscillating_swept": "refuse", "if_chain.settling_policy": "refuse", "if_chain.settling_ratio": 0.2, "if_chain.output_tolerance_v": 1.0,
          "if_chain.input_error_bound_v": 1e-3, "record.fs_hz": 6000.0, "record.oversample": 2,
          "if_chain.post_sections": 1,                                              # C2c: the C1 topology control is now a scope-7 control (build_lab/C2c/IMPLEMENTATION_NOTES.md, test changes)
          "if_chain.enabled": False}
S8_NEW = {"adc.n_bits": 10, "adc.v_ref_v": 1.1, "adc.input_range": "unipolar", "adc.clock": "independent", "adc.analog_noise_sigma_v": 1e-3, "adc.jitter_sigma_s": 1e-6,
          "adc.aperture_t_a_s": 1e-6, "adc.gain_error": 0.01, "adc.offset_v": 0.05, "adc.dither_amplitude_lsb": 0.5, "adc.dither_subtractive": True, "adc.impairment_seed": 7,
          "record.fs_hz": 6000.0, "record.n_samples": 4000, "record.oversample": 4, "record.t0_s": 0.01, "adc.enabled": False}
S9_NEW = {"dsp.route": "range_time", "dsp.window": "blackman", "dsp.n_fft": 2048, "dsp.dc": "fit", "dsp.taper_correction": True, "dsp.beat_sign": "project_convention", "dsp.declared_range_m": 0.9,
          "dsp.keep_start_s": 0.0005, "dsp.keep_stop_s": 0.007, "dsp.record_start_s": 0.1, "dsp.record_stop_s": 2.0, "dsp.f_bracket_lo_hz": 1.0, "dsp.f_bracket_hi_hz": 3.0,
          "dsp.iq_imbalance_correction": "requested", "dsp.stft_segment_length": 256, "dsp.stft_hop": 64, "dsp.sfcw_settle_s": 0.0004, "dsp.sfcw_max_range_m": 1.5, "record.fs_hz": 6400.0,
          "record.n_samples": 16000}


def s9_context(path):
    """A preset state in which the DSP field `path` is active: the first waveform / route pair whose engine parameter list holds the field."""
    if path in ("dsp.route", "record.fs_hz", "record.n_samples"):
        return H.preset(H.SAW)
    for name in (H.SAW, H.CWI, H.SFI):
        st0 = H.preset(name)
        for route in K.ROUTES_BY_WAVEFORM[st0.generator.kind]:
            st = L.set_fields(st0, [("dsp.route", route)])
            if U._is_active(st, path)[0]:
                return st
    raise AssertionError(f"no waveform / route makes {path} active")


@pytest.mark.parametrize("scope, table", [("S7", S7_NEW), ("S8", S8_NEW), ("S9", S9_NEW)])
def test_every_control_of_the_scope_changes_the_intended_labstate_field(scope, table):
    assert set(table) == set(K._CONTROL_PATHS[scope])                       # the table exercises EVERY control of the compute layer's registry
    lab = H.make_lab(scope, H.preset(H.SAW) if scope == "S9" else None, start=False)
    p, store = lab.panel, lab.store
    for path, new in table.items():
        if scope == "S9":
            store.replace(s9_context(path))
        row = p.control_rows[path]
        old_state = store.state
        if L.get_field(old_state, path) == new:                              # the preset already holds this value (e.g. taper_correction of the reference): use another legal one
            new = (not new) if isinstance(new, bool) else (new * 1.1 if isinstance(new, float) else (new + 1 if isinstance(new, int) else next(c for c in row.spec.choices if c != new)))
        if row.auto is not None:
            row.auto.value = False                                          # the 'auto (None)' box unchecked: the number is used
        row.widget.value = row.to_widget(new)
        got = L.get_field(store.state, path)
        assert got == new or (isinstance(new, float) and got == pytest.approx(new, rel=1e-12)), (path, got, new)
        assert row.error == ""
        ch = L.changed_blocks(old_state, store.state)
        assert ch, f"{path}: the change moved no block hash"
        assert set(ch) <= set(row.spec.invalidates("integrated")), (path, ch, row.spec.invalidates("integrated"))
    assert lab.store.state != H.preset(H.SAW) or scope == "S9"


def test_a_refused_value_is_not_applied_and_is_flagged_on_the_control(lab7):
    row = lab7.panel.control_rows["if_chain.lpf_order"]
    st0 = lab7.store.state
    row.widget.value = 99                                                   # above the engine's maximum order
    assert lab7.store.state == st0 and row.error and row.widget.layout.border
    assert "REFUSED" in row.chip.value and "REFUSED" in lab7.ctrl.message.value
    row.widget.value = row.to_widget(L.get_field(st0, "if_chain.lpf_order"))
    assert row.error == "" and not row.widget.layout.border
    assert lab7.store.state == st0
    assert "REFUSED" not in row.chip.value and "REFUSED" not in lab7.ctrl.message.value            # finding ui-A1c-F06: the refusal text does not outlive the correction


def test_a_refusal_chip_and_message_are_cleared_by_the_next_value_the_lab_accepts(lab7):
    """finding ui-A1c-F06: root cause lab_ui.LabController._clear_error resets the error flag and border only; `lab_view_c.install_refusal_clearing` clears the chip and the message
    the refusal wrote (exactly those, and only while they are still on screen)."""
    ctrl, store, row = lab7.ctrl, lab7.store, lab7.panel.control_rows["if_chain.lpf_order"]
    st0 = store.state
    order0 = L.get_field(st0, "if_chain.lpf_order")
    assert ctrl.__dict__.get("_a1c_refusal_clear") and V.install_refusal_clearing(ctrl) is False        # installed once, idempotent
    try:
        row.widget.value = 0                                                                           # the engine needs an order >= 1
        assert row.error and "REFUSED" in row.chip.value and "REFUSED" in ctrl.message.value and store.state == st0
        row.widget.value = order0 + 1                                                                  # valid value: ACCEPTED (state changes), the refusal text must go
        assert L.get_field(store.state, "if_chain.lpf_order") == order0 + 1 and row.error == ""
        assert "REFUSED" not in row.chip.value and ctrl.message.value == ""
        assert not row.widget.layout.border
        # a refusal followed by a DIFFERENT lab message: the later message is not erased by the correction
        row.widget.value = 0
        assert "REFUSED" in ctrl.message.value
        ctrl.notify("another message", "info")
        row.widget.value = order0                                                                      # accepted again
        assert "REFUSED" not in row.chip.value and "another message" in ctrl.message.value
        ctrl.notify("")
        # the chip of the CONTROL after the correction is the one the validation gives (not a blind blank): nothing flagged on this preset
        assert row.chip.value == "" and row.flag_status == ""
        # refusing a control must not touch the chip of an unrelated control
        other = lab7.panel.control_rows["if_chain.lpf_fc_hz"]
        other.chip.value = "<b>kept</b>"
        row.widget.value = 0
        row.widget.value = order0
        assert other.chip.value == "<b>kept</b>"
        other.chip.value = ""
    finally:
        row.widget.value = order0
        assert store.state == st0 and "REFUSED" not in row.chip.value
        lab7.settle()


# ============================================================================================================ stale indicator, debounce, recomputation against the independent oracle
def test_a_change_marks_the_scope_stale_then_the_debounced_recomputation_matches_the_oracle(lab7):
    p, ctrl, store = lab7.panel, lab7.ctrl, lab7.store
    st0 = store.state
    assert p.status() == "CURRENT" and p.fresh() and p.block_overlay is None and p.results() is not None
    p.show("s7_spectrum")
    v = p.slots["s7_spectrum"].view
    png0 = v.png
    fc = p.control_rows["if_chain.lpf_fc_hz"]
    fc.widget.value = fc.to_widget(2000.0)
    st1 = store.state
    assert L.get_field(st1, "if_chain.lpf_fc_hz") == 2000.0 and ctrl.debouncer.pending() == ("auto",)
    assert L.changed_blocks(st0, st1) == ("B7", "B8", "B9")                 # lab_core's exact invalidation: B1 ... B6 untouched
    assert p.status() == "STALE" and p.block_overlay == "STALE" and not p.fresh() and p.results() is None
    assert v.overlay == "STALE" and "STALE" in v.flag.value and v.png != png0       # the figure is redrawn with the watermark, never as current
    assert all(e.stale for e in ctrl.registry.entries() if e.source == "s7_spectrum")
    assert "PREVIOUS configuration" in p.derived_box.value and "STALE" in p.bar.badge.value and "OBSOLETE" in p.bar.footer.value
    n_render = renders(p)
    lab7.settle()
    assert p.status() == "CURRENT" and p.fresh() and v.overlay is None and not any(e.stale for e in ctrl.registry.entries())
    assert renders(p) == n_render + 1                                         # ONE recomputation for the change
    assert "PREVIOUS configuration" not in p.derived_box.value
    for pid in K.plot_ids("S7"):                                              # the displayed plots are those of an independent run of the new configuration
        assert H.series_equal(p.slots[pid].plot, H.oracle_plot(pid, st1)), pid
    d = H.oracle_derived("S7", st1)
    assert list(p.derived) == list(d)
    rows = {r["name"]: r for r in p.derived_table_rows()}
    for name, dv in d.items():
        assert rows[name]["value"] == dv.value or (isinstance(dv.value, float) and np.isnan(dv.value))
    for name in V.KEY_DERIVED["S7"]:
        if name in d:
            assert f'data-name="{name}"' in p.derived_box.value
    assert [r.cid for r in p.conditions] == [c.cid for c in T.conditions("S7")]
    restore(lab7, st0)
    assert p.status() == "CURRENT" and L.get_field(store.state, "if_chain.lpf_fc_hz") == st0.if_chain.lpf_fc_hz


def test_the_cutoff_changes_the_filter_response_and_the_corner_marker_of_the_plot(lab7):
    p, store = lab7.panel, lab7.store
    st0 = store.state
    assert [v for v in p.slots["s7_response"].plot.vlines if v.name == "low-pass corner"][0].x == st0.if_chain.lpf_fc_hz
    order = st0.if_chain.lpf_order
    assert not st0.if_chain.hpf_enabled and st0.if_chain.gain_v == 1.0 and st0.if_chain.lpf_family == "butterworth"
    for fc in (1000.0, 2000.0):
        row = p.control_rows["if_chain.lpf_fc_hz"]
        row.widget.value = row.to_widget(fc)
        lab7.settle()
        pl = p.slots["s7_response"].plot
        assert [v for v in pl.vlines if v.name == "low-pass corner"][0].x == fc
        sec = pl.get("low-pass section")                                      # closed form of a Butterworth low-pass of order n: -10 log10 (1 + (f / fc)^(2n)) dB
        f = sec.x
        assert np.allclose(sec.y, -10 * np.log10(1 + (f / fc) ** (2 * order)), rtol=0, atol=1e-6)
        assert np.allclose(pl.get("chain total").y, sec.y, atol=1e-6)         # unit gain, no high-pass: the chain is the section
    restore(lab7, st0)


def test_unchanged_value_recomputes_nothing_and_a_cache_hit_redraws_without_computing(lab7):
    p, store = lab7.panel, lab7.store
    st0 = store.state
    n = renders(p)
    row = p.control_rows["if_chain.lpf_order"]
    row.widget.value = row.widget.value                                   # no change
    assert lab7.ctrl.debouncer.pending() == () and renders(p) == n
    row.widget.value = 3
    lab7.settle()
    assert renders(p) == n + 1 and p.fresh()
    restore(lab7, st0)                                                     # the first configuration is still in the cache: a hit, redrawn
    assert p.status() == "CURRENT" and p.fresh() and renders(p) == n + 2
    assert H.series_equal(p.slots["s7_response"].plot, H.oracle_plot("s7_response", st0))
    assert p.slots["s7_response"].view.overlay is None


def test_returning_to_a_cached_configuration_draws_once_and_never_shows_other_results_as_current():
    lab = H.make_lab("S7")
    p, store = lab.panel, lab.store
    st_a = store.state
    p.show("s7_response")
    v = p.slots["s7_response"].view
    order = p.control_rows["if_chain.lpf_order"]
    order.widget.value = 3                                                  # configuration B, computed and held
    lab.settle()
    order.widget.value = 4                                                  # configuration C: stale, not computed
    assert p.status() == "STALE" and v.overlay == "STALE" and not p.fresh()
    n0 = v.renders
    store.replace(st_a)                                                     # back to A, still cached: one draw of A (never B without its watermark)
    assert p.status() == "CURRENT" and p.fresh() and v.overlay is None
    assert v.renders - n0 == 1
    assert H.series_equal(p.slots["s7_response"].plot, H.oracle_plot("s7_response", st_a))
    lab.settle()


# ============================================================================================================ modes and downstream blocks
def test_isolated_mode_ignores_upstream_changes_and_integrated_mode_does_not():
    lab = H.make_lab("S7", mode="isolated")
    p, store = lab.panel, lab.store
    assert store.state.mode == "isolated" and p.status() == "CURRENT" and "ISOLATED" in p.mode_html.value
    n, h0 = renders(p), L.block_hash(store.state, "B7")
    store.set("generator.bandwidth_hz", store.state.generator.bandwidth_hz * 0.9)            # an upstream block: B7 is studied with the canonical upstream
    lab.settle()
    assert L.block_hash(store.state, "B7") == h0 and p.status() == "CURRENT" and renders(p) == n and lab.ctrl.debouncer.pending() == ()
    store.set("mode", "integrated")
    lab.settle()
    assert "INTEGRATED" in p.mode_html.value and p.status() == "CURRENT" and renders(p) == n + 1
    store.set("generator.bandwidth_hz", store.state.generator.bandwidth_hz * 1.05)
    assert p.status() == "STALE"
    lab.settle()
    assert p.status() == "CURRENT"
    # the isolated results are those of the canonical upstream: equal to an independent isolated run
    st_iso = dataclasses.replace(L.set_fields(H.short_saw(), [("if_chain.lpf_fc_hz", 2000.0)]), mode="isolated")
    lab2 = H.make_lab("S7", st_iso, mode="isolated")
    for pid in ("s7_response", "s7_waveform", "s7_spectrum"):
        assert H.series_equal(lab2.panel.slots[pid].plot, H.oracle_plot(pid, st_iso)), pid


def test_isolated_predicates_are_evaluated_on_the_canonical_upstream():
    lab = H.make_lab("S7", mode="isolated")
    p, store = lab.panel, lab.store
    store.set("generator.bandwidth_hz", store.state.generator.bandwidth_hz * 4.0)          # the user's upstream differs from the canonical one; B7 is studied with the canonical one
    lab.settle()
    canon = L.canonical_state(store.state, "B7")
    assert canon.generator != store.state.generator and p.effective_state() == canon
    ex = V.scope_extras("S7", canon, p.results(), p.holder.options, {k: s.plot for k, s in p.slots.items()}, p.derived)
    on_canon = T.evaluate_conditions("S7", canon, ex)
    on_user = T.evaluate_conditions("S7", store.state, ex)
    assert [(r.cid, r.status, r.value) for r in p.conditions] == [(r.cid, r.status, r.value) for r in on_canon]
    assert [(r.cid, r.value) for r in on_canon] != [(r.cid, r.value) for r in on_user]       # the test discriminates: the user's chain would give other numbers
    assert p.status() == "CURRENT"


def test_a_change_in_the_if_chain_updates_the_downstream_adc_scope_and_mirrors_shared_fields():
    lab = H.make_lab("S7")
    p7 = lab.panel
    p8 = V.make_panel("S8", lab.ctrl, runner=H.SHARED)
    lab.ctrl.start()
    lab.settle()
    assert p8.status() == "CURRENT" and p8.fresh()
    st0 = lab.store.state
    fc = p7.control_rows["if_chain.lpf_fc_hz"]
    fc.widget.value = fc.to_widget(1500.0)
    assert p7.status() == "STALE" and p8.status() == "STALE" and p8.block_overlay == "STALE"       # B8 is downstream of B7
    lab.settle()
    assert p7.status() == "CURRENT" and p8.status() == "CURRENT"
    st1 = lab.store.state
    for pid in K.plot_ids("S8"):
        assert H.series_equal(p8.slots[pid].plot, H.oracle_plot(pid, st1)), pid
    d = H.oracle_derived("S8", st1)
    assert all(p8.derived[k].value == d[k].value for k in d if not (isinstance(d[k].value, float) and np.isnan(d[k].value)))
    # the shared time base: S7 owns record.fs_hz, S8 shows a mirror; both directions
    owner, mirror = p7.control_rows["record.fs_hz"], p8.control_rows["record.fs_hz"]
    assert isinstance(owner, U.ControlRow) and isinstance(mirror, V.MirrorRow) and mirror.widget.value == owner.widget.value == 8.0
    mirror.widget.value = 6.0                                           # display unit kHz
    assert L.get_field(lab.store.state, "record.fs_hz") == 6000.0 and owner.widget.value == 6.0 and p7.status() == "STALE" and p8.status() == "STALE"
    owner.widget.value = 8.0
    assert L.get_field(lab.store.state, "record.fs_hz") == 8000.0 and mirror.widget.value == 8.0
    lab.settle()
    assert p7.status() == "CURRENT" and p8.status() == "CURRENT"
    assert L.get_field(lab.store.state, "if_chain.lpf_fc_hz") == 1500.0 and st0 != lab.store.state
    owner.widget.disabled = True                                          # the mirror follows the owner's enabled state and chip
    owner.chip.value = "<b>owner chip</b>"
    mirror._follow(None)
    assert mirror.widget.disabled is True and mirror.chip.value == "<b>owner chip</b>"
    owner.widget.disabled = False
    owner.chip.value = ""
    mirror._follow(None)
    assert mirror.widget.disabled is False and mirror.chip.value == ""
    # a mirror of a value the engine refuses: nothing is applied (the owner's validation answers) and the state is untouched
    before = lab.store.state
    mirror.widget.value = -1.0
    assert lab.store.state == before
    assert "REFUSED" in owner.chip.value and "REFUSED" in lab.ctrl.message.value
    mirror.widget.value = 6.0                                             # the mirror is corrected with ANOTHER valid value: the state changes (the mirror follows the owner and copies its still-refused chip
    assert L.get_field(lab.store.state, "record.fs_hz") == 6000.0         # before `_clear_error` runs), then the owner's chip, the message line and the mirror's own chip are cleared (F06)
    assert owner.error == "" and "REFUSED" not in owner.chip.value and "REFUSED" not in mirror.chip.value and "REFUSED" not in lab.ctrl.message.value
    mirror.widget.value = 8.0
    assert lab.store.state == before
    # a panel attached late: a block nobody computed waits; a result of the current configuration that the shared cache already holds is drawn at once
    lab2 = H.make_lab("S8")
    p7late = V.make_panel("S7", lab2.ctrl, runner=H.SHARED)
    assert p7late.status() == "NOT_COMPUTED" and not p7late.fresh() and all(s.view.widget.layout.display == "none" for s in p7late.slots.values())
    assert not lab2.ctrl.bars["B7"].run_button.disabled                        # the Run button knows that a compute is registered
    b7 = H.SHARED.run(lab2.store.state, "B7", explicit=True, blocks=("B7",), with_truth=False).blocks["B7"]
    lab2.ctrl.cache.put("B7", lab2.store.state, b7)
    lab2.ctrl._refresh_block("B7")
    assert p7late.fresh() and p7late.status() == "CURRENT" and p7late.slots["s7_response"].plot.evaluated and p7late.slots["s7_response"].view.widget.layout.display == ""
    assert isinstance(lab2.panel.control_rows["record.fs_hz"], U.ControlRow) and isinstance(p7late.control_rows["record.fs_hz"], V.MirrorRow)


# ============================================================================================================ disabled and refused combinations, with the reason
def test_inactive_fields_are_disabled_with_the_reason_and_listed(lab7):
    p, store = lab7.panel, lab7.store
    st0 = store.state
    assert not st0.if_chain.hpf_enabled
    for path in ("if_chain.hpf_family", "if_chain.hpf_order", "if_chain.hpf_fc_hz"):
        row = p.control_rows[path]
        assert row.widget.disabled and row.reason.startswith("inactive") and "hpf_enabled" in row.reason, path
    dis = K.disabled_controls("S7", p.effective_state())
    assert {"if_chain.hpf_family", "if_chain.hpf_order", "if_chain.hpf_fc_hz", "if_chain.lpf_ripple_db", "if_chain.period_s"} <= set(dis)
    for path, why in dis.items():
        assert f"<code>{path}</code>" in p.disabled_html.value and _html.escape(why, quote=True) in p.disabled_html.value
    tip = getattr(p.control_rows["if_chain.lpf_ripple_db"].widget, "tooltip", None) or getattr(p.control_rows["if_chain.lpf_ripple_db"].widget, "description_tooltip", None)
    assert tip is None or "inactive" in tip                                  # the reason is in the tooltip where the trait exists
    store.set("if_chain.hpf_enabled", True)
    assert not p.control_rows["if_chain.hpf_fc_hz"].widget.disabled and "<code>if_chain.hpf_fc_hz</code>" not in p.disabled_html.value
    restore(lab7, st0)


def test_a_waveform_that_cannot_support_the_route_is_refused_with_the_engine_parameter_and_draws_nothing():
    st = L.set_fields(H.preset(H.CWI), [("dsp.route", "range_doppler")])        # CW has no range-Doppler processing
    lab = H.make_lab("S9", st)
    p = lab.panel
    assert p.status() == "REFUSED"
    assert all(not s.view.png for s in p.slots.values()) and all(s.view.widget.layout.display == "none" for s in p.slots.values())
    txt = H.html_text(p.slots["s9_rd_map"].status_html.value)
    assert "REFUSED" in txt and "dsp.route" in txt
    assert [e for e in lab.ctrl.registry.entries() if e.plot_id.startswith("s9_")] == []
    assert "REFUSED" in H.html_text(p.derived_box.value)
    av = dict(re.findall(r"data-plot='(\w+)' data-available='(\d)'", p.available_html.value))
    assert av == {pid: str(int(K.plot_availability(pid, p.effective_state())[0])) for pid in K.plot_ids("S9")} and set(av.values()) == {"0"}
    lab.store.set("dsp.route", "cw_displacement")                              # the same record with a supported route: the figures appear
    lab.settle()
    assert p.status() == "CURRENT" and p.slots["s9_displacement"].plot.evaluated and p.slots["s9_displacement"].view.widget.layout.display == ""


def test_scope_9_plots_follow_the_waveform_and_the_route(lab9):
    p = lab9.panel
    st = p.effective_state()
    assert st.generator.kind == "sawtooth" and st.dsp.route == "fmcw_displacement"
    av = dict(re.findall(r"data-plot='(\w+)' data-available='(\d)'", p.available_html.value))
    for pid in K.plot_ids("S9"):
        ok, status, par, why = K.plot_availability(pid, st)
        slot = p.slots[pid]
        assert av[pid] == str(int(ok))
        assert slot.plot.status == (status if not ok else ("NEEDS_RUN" if slot.cost == "run" else "EVALUATED")), pid
        if not ok:
            assert slot.view.widget.layout.display == "none" and slot.shown is None and slot.view.png == b""
            assert why[:30] in H.html_text(slot.status_html.value) and slot.plot.parameter == par
    for pid in ("s9_matrix", "s9_range_profile", "s9_doppler", "s9_displacement", "s9_motion_spectrum"):
        assert p.slots[pid].plot.evaluated, pid
    for pid in ("s9_rd_map", "s9_range_time", "s9_position", "s9_spectrogram", "s9_cfar"):
        assert p.slots[pid].plot.status == "NOT_APPLICABLE" and p.slots[pid].plot.parameter == "dsp.route"
    assert "range_doppler" in H.html_text(p.slots["s9_rd_map"].status_html.value)       # the route the plot needs is named


def test_cw_and_sfcw_produce_no_chirp_products_and_the_sfcw_profile_has_its_own_plot():
    cw = H.make_lab("S9", H.preset(H.CWI))
    for pid in ("s9_matrix", "s9_range_profile", "s9_rd_map", "s9_range_time", "s9_position", "s9_cfar"):
        sl = cw.panel.slots[pid]
        assert sl.plot.status == "NOT_APPLICABLE" and sl.plot.parameter == "generator.kind" and "CW record" in H.html_text(sl.status_html.value)
        assert sl.view.widget.layout.display == "none" and not sl.view.png
    for pid in ("s9_doppler", "s9_displacement", "s9_motion_spectrum"):
        assert cw.panel.slots[pid].plot.evaluated
    d = cw.panel.derived                                                       # the researcher's case: the lab-class CW run with the 0.2 Hz oscillation
    assert d["simulated_oscillation_frequency_hz"].kind == "ground_truth" and d["simulated_oscillation_frequency_hz"].value == 0.2
    assert abs(d["oscillation_frequency_hz"].value - 0.2) < 1e-4 and d["oscillation_frequency_hz"].kind == "estimate"
    assert "SIMULATED TRUTH" in cw.panel.derived_box.value and 'data-name="oscillation_frequency_hz"' in cw.panel.derived_box.value
    sf = H.make_lab("S9", H.preset(H.SFI))
    ps = sf.panel
    assert ps.slots["s9_range_profile"].plot.evaluated and ps.slots["s9_displacement"].plot.evaluated
    for pid in ("s9_matrix", "s9_rd_map", "s9_range_time", "s9_position"):
        assert ps.slots[pid].plot.status == "NOT_APPLICABLE" and "SFCW" in H.html_text(ps.slots[pid].status_html.value)
    assert [v.name for v in ps.slots["s9_range_profile"].plot.vlines] == ["unambiguous range"]


# ============================================================================================================ view options never invalidate
def test_a_view_option_recomputes_the_plot_only_and_never_invalidates(lab7):
    p, store, holder = lab7.panel, lab7.store, lab7.panel.holder
    h0 = L.block_hash(store.state, "B7")
    n = renders(p)
    base = p.slots["s7_spectrum"].plot
    assert holder.options.s7_spectrum_window == "hann"
    row = p.view_rows["s7_spectrum_window"]
    row.widget.value = "rectangular"
    assert holder.options.s7_spectrum_window == "rectangular" and lab7.ctrl.debouncer.pending() == ("view:S7",)
    assert L.block_hash(store.state, "B7") == h0 and p.status() == "CURRENT"                  # nothing is stale: the option is display only
    lab7.settle()
    assert renders(p) == n and p.status() == "CURRENT"                                         # no engine recomputation of the chain
    new = p.slots["s7_spectrum"].plot
    assert not H.series_equal(base, new)
    assert H.series_equal(new, H.oracle_plot("s7_spectrum", store.state, {"s7_spectrum_window": "rectangular"}))
    p.view_rows["s7_stft_window"].widget.value = "blackman"                                    # an option of another plot leaves this plot bit-identical
    lab7.settle()
    both = {"s7_spectrum_window": "rectangular", "s7_stft_window": "blackman"}
    assert H.series_equal(p.slots["s7_spectrum"].plot, new)
    assert not H.series_equal(p.slots["s7_spectrogram"].plot, H.oracle_plot("s7_spectrogram", store.state))
    assert H.series_equal(p.slots["s7_spectrogram"].plot, H.oracle_plot("s7_spectrogram", store.state, both))
    seg = p.view_rows["s7_stft_segment"]                                                       # a bad value is refused by the options and shown on the control
    seg.auto.value = False
    start = holder.options.s7_stft_segment
    assert start == V.VIEW_START["s7_stft_segment"]
    seg.widget.value = 2
    assert holder.options.s7_stft_segment == start and "options.s7_stft_segment" in seg.error.value
    seg.widget.value = 400
    lab7.settle()
    assert holder.options.s7_stft_segment == 400 and seg.error.value == ""
    assert p.slots["s7_spectrogram"].plot.derived["stft_segment_s"].value == pytest.approx(400 / store.state.record.fs_hz, rel=1e-12)
    c8 = [r for r in p.conditions if r.cid == "S7-C8"][0]                                       # the segment of the view reaches the validity predicate
    exp8 = [r for r in T.evaluate_conditions("S7", p.effective_state(), {"segment_length": 400}) if r.cid == "S7-C8"][0]
    assert (c8.status, c8.value) == (exp8.status, exp8.value)
    holder.reset()
    lab7.settle()
    assert H.series_equal(p.slots["s7_spectrum"].plot, base) and seg.auto.value is True


def test_the_dynamic_range_option_reaches_the_maps_and_the_decimation_budget_the_curves(lab7):
    p, holder = lab7.panel, lab7.panel.holder
    p.show("s7_spectrogram")
    v = p.slots["s7_spectrogram"].view
    png = v.png
    holder.set("s9_stft_dynamic_range_db", 30.0)
    lab7.settle()
    assert v.dyn_db == 30.0 and v.png != png
    holder.set("max_points", 500)
    lab7.settle()
    assert p.slots["s7_waveform"].view.max_points == 500
    holder.reset()
    lab7.settle()
    assert v.dyn_db == 60.0 and p.slots["s7_waveform"].view.max_points == 6000


# ============================================================================================================ scope 8: the synthetic educational ADC examples
def test_adc_examples_set_the_converter_and_the_derived_quantities_follow(lab8):
    p, store = lab8.panel, lab8.store
    st0 = store.state
    assert [e.name for e in K.adc_examples()] == list(p.example_dd.options)
    for ex, vref in (("10 bit, 5 V reference, unipolar", 5.0), ("10 bit, 1.1 V reference, unipolar", 1.1)):
        p.example_dd.value = ex
        p.example_bias.value = True
        p.example_button.click()
        lab8.settle()
        a = store.state.adc
        assert (a.n_bits, a.v_ref_v, a.input_range, a.offset_v) == (10, vref, "unipolar", 0.5 * vref)
        assert p.status() == "CURRENT" and "applied" in p.example_msg.value
        d = p.derived
        assert d["lsb_v"].value == pytest.approx(vref / 1024, rel=1e-15) and d["code_count"].value == 1024 and d["full_scale_v"].value == vref        # closed form: unipolar FS = Vref
        assert U.eng_format(vref / 1024, "V") in H.html_text(p.derived_box.value)
        assert [r.status for r in p.conditions if r.cid == "S8-C7"] == ["SATISFIED"]                       # the bias lifts the beat into the unipolar range
        assert H.series_equal(p.slots["s8_quantized"].plot, H.oracle_plot("s8_quantized", store.state))
        assert p.control_rows["adc.n_bits"].widget.value == 10 and p.control_rows["adc.v_ref_v"].widget.value == vref
    restore(lab8, st0)
    p.example_bias.value = False
    p.example_button.click()
    lab8.settle()
    assert store.state.adc.offset_v == 0.0 and [r.status for r in p.conditions if r.cid == "S8-C7"] == ["VIOLATED"]
    assert "offset 0 V" in p.example_msg.value and "clipped at code 0" in p.example_msg.value
    restore(lab8, st0)
    # ui-A1c-F01: an UNCHECKED box after a biased apply really removes the bias, and the message is derived from the resulting state (it said 'no bias' while 2.5 V stayed)
    p.example_dd.value = "10 bit, 5 V reference, unipolar"
    p.example_bias.value = True
    p.example_button.click()
    lab8.settle()
    assert store.state.adc.offset_v == 2.5 and "DC offset" in p.example_msg.value and "2.5" in H.html_text(p.example_msg.value)
    p.example_bias.value = False
    p.example_button.click()
    lab8.settle()
    assert store.state.adc.offset_v == 0.0 and "offset 0 V" in p.example_msg.value and "DC offset" not in p.example_msg.value
    d0 = p.derived
    assert d0["i_no_overload"].value is False and d0["i_n_saturated"].value > 0                         # the converter state says what the message says
    restore(lab8, st0)
    assert p.apply_example("no such example") is None and "REFUSED" in p.example_msg.value
    assert store.state == st0


def test_an_adc_that_clips_violates_the_hard_condition_and_the_headroom_is_negative():
    lab = H.make_lab("S8", H.short_saw(("adc.v_ref_v", 0.05)))                  # +-50 mV against a beat of +-260 mV
    p = lab.panel
    d = p.derived
    assert d["i_no_overload"].value is False and d["i_saturation_headroom_db"].value < 0 and d["i_n_saturated"].value > 0
    c2 = [r for r in p.conditions if r.cid == "S8-C2"][0]
    assert c2.status == "VIOLATED" and c2.severity == "hard" and c2.value < 0
    assert "lab-chip-REFUSED" in p.validity_chip.value and "S8-C2" in H.html_text(p.validity_chip.value)
    ok = H.make_lab("S8")
    assert [r.status for r in ok.panel.conditions if r.cid == "S8-C2"] == ["SATISFIED"] and ok.panel.derived["i_saturation_headroom_db"].value > 0


# ============================================================================================================ CA-CFAR: the plot of declared cost class 'run'
def test_cfar_has_its_own_run_button_and_never_shows_an_obsolete_figure():
    st = H.with_route(H.SAW, "range_doppler")
    lab = H.make_lab("S9", st)
    p = lab.panel
    slot = p.slots["s9_cfar"]
    assert slot.cost == "run" and slot.run_button is not None and not slot.run_button.disabled
    assert slot.plot.status == "NEEDS_RUN" and slot.view.widget.layout.display == "none" and "NEEDS RUN" in slot.status_html.value
    p.holder.set("s9_cfar_sum_rtol", 0.1)                                    # raised KNOWINGLY: the engine refuses a large dynamic range by name otherwise
    lab.settle()
    assert slot.plot.status == "NEEDS_RUN"
    slot.run_button.click()
    assert slot.plot.status == "EVALUATED" and slot.shown is slot.plot and slot.view.widget.layout.display == ""
    assert len(slot.child_views) == 1 and "s9_cfar.range_cut" in p.views() and slot.children_box.children
    ref = H.oracle_plot("s9_cfar", st, {"s9_cfar_sum_rtol": 0.1}, explicit=True)
    assert H.series_equal(slot.plot, ref) and H.series_equal(slot.child_views["s9_cfar.range_cut"].plot, ref.children[0])
    assert slot.view.overlay is None
    p.refresh()                                                               # a refresh at the key of the Run (nothing changed) keeps the plot: the Run applies to this configuration and these options
    assert slot.plot.status == "EVALUATED" and slot.shown is slot.plot and slot.view.overlay is None
    p.holder.set("s9_cfar_pfa", 1e-3)                                         # a change of a CFAR parameter makes the figure obsolete: STALE, the Run button recomputes
    lab.settle()
    assert slot.plot.status == "NEEDS_RUN" and slot.view.overlay == "STALE" and slot.view.widget.layout.display == ""
    assert "PREVIOUS configuration" in H.html_text(slot.status_html.value)
    slot.run_button.click()
    assert slot.plot.status == "EVALUATED" and slot.view.overlay is None
    assert H.series_equal(slot.plot, H.oracle_plot("s9_cfar", st, {"s9_cfar_sum_rtol": 0.1, "s9_cfar_pfa": 1e-3}, explicit=True))
    lab.store.set("dsp.window", "hamming")                                    # a state change recomputes the block; the plot needs a new Run again
    lab.settle()
    p.ctrl.run("B9")
    assert slot.plot.status == "NEEDS_RUN"
    p.holder.reset()                                                          # the default options: the engine refuses by name (sum_rtol) and nothing is drawn
    lab.settle()
    slot.run_button.click()
    assert slot.plot.status == "REFUSED" and slot.plot.parameter == "sum_rtol" and slot.shown is None and "sum_rtol" in H.html_text(slot.status_html.value)
    with pytest.raises(L.LabRefusal):
        p.run_plot("s9_doppler")
    with pytest.raises(L.LabRefusal):
        p.show("not_a_plot")


# ============================================================================================================ engine refusal at run: REFUSED, named parameter, recovery
def test_an_observation_that_is_too_short_is_refused_by_the_engine_and_recovers():
    lab = H.make_lab("S9", H.short_saw(("targets[t1].osc_frequency_hz", 10.0)))     # 0.625 s record against the oscillation fit
    p = lab.panel
    assert p.status() == "REFUSED" and "observation_time" in lab.ctrl.refused_runtime["B9"]
    assert p.derived == {} and not p.fresh() and all(not s.view.png for s in p.slots.values())
    assert "observation_time" in H.html_text(p.slots["s9_displacement"].status_html.value) and "observation_time" in H.html_text(p.derived_box.value)
    assert "REFUSED" in lab.ctrl.bars["B9"].badge.value
    lab.store.set_many([("record.n_samples", 20090), ("targets[t1].osc_frequency_hz", 2.0)])        # the reference scene: 5 periods
    lab.settle()
    assert p.status() == "NOT_COMPUTED" or p.status() == "STALE" or p.status() == "REFUSED"
    lab.ctrl.run("B9")
    assert p.status() == "CURRENT" and p.slots["s9_displacement"].plot.evaluated and p.derived["oscillation_frequency_hz"].kind == "estimate"
    assert abs(p.derived["oscillation_frequency_hz"].value - 2.0) < 1e-3 and p.slots["s9_displacement"].view.widget.layout.display == ""


# ============================================================================================================ the validity predicates of this configuration
def test_validity_conditions_are_evaluated_for_the_configuration_and_update_with_it(lab7):
    p, store = lab7.panel, lab7.store
    st0 = store.state
    ex = V.scope_extras("S7", p.effective_state(), p.results(), p.holder.options, {k: s.plot for k, s in p.slots.items()}, p.derived)
    exp = T.evaluate_conditions("S7", p.effective_state(), ex)
    assert [(r.cid, r.status, r.value) for r in p.conditions] == [(r.cid, r.status, r.value) for r in exp]
    for r in exp:
        assert f'data-cid="{r.cid}"' in p.conditions_html.value
    assert "VALIDITY" in p.validity_chip.value
    store.set("if_chain.lpf_fc_hz", 0.75 * store.state.record.fs_hz)           # a corner above Nyquist violates 'analog filter protects the sampler' (f_c,LP <= f_s / 2: exact)
    c6 = [r for r in p.conditions if r.cid == "S7-C6"][0]
    assert c6.status == "VIOLATED" and c6.severity == "advisory" and c6.value == 0.75 * store.state.record.fs_hz and c6.limit == 0.5 * store.state.record.fs_hz
    assert "S7-C6" in H.html_text(p.validity_chip.value) and "lab-chip-DERIVED_CONDITIONAL" in p.validity_chip.value
    assert any(q.qid == "fb_max_hz" and q.status == "EVALUATED" for q in p.quantities)
    store.replace(st0)
    lab7.settle()
    assert [r for r in p.conditions if r.cid == "S7-C6"][0].status == "SATISFIED"
    assert "lab-quantities" in p.quantities_html.value and p.quantities_acc.selected_index is None


# ============================================================================================================ tabs, laziness, registry
def test_only_the_selected_tab_is_drawn_and_the_oscilloscope_registry_follows():
    lab = H.make_lab("S7")
    p, reg = lab.panel, lab.ctrl.registry
    p.show("s7_response")
    others = [s for pid, s in p.slots.items() if pid != "s7_response"]
    assert p.slots["s7_response"].active and not any(s.active for s in others) and p.slots["s7_response"].view.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert all(s.view.renders == 0 and s.view.png == b"" for s in others)         # tabs never shown are not rendered
    p.show("s7_iq")
    assert p.slots["s7_iq"].view.renders >= 1 and p.slots["s7_iq"].view.png and not p.slots["s7_response"].active
    ents = [e for e in reg.entries() if e.plot_id == "s7_response"]
    assert {e.label for e in ents} == {s.name for s in p.slots["s7_response"].plot.series} and all(e.block == "B7" for e in ents)
    names = {t.name for t in p.traces()}                                          # the traces the panel exports for an experiment are the series of its evaluated plots
    assert {K._safe_name(s.name) for s in p.slots["s7_response"].plot.series} <= names
    sc = p.scalars()
    assert any(s.name.startswith("S7.") for s in sc) and all(isinstance(s.value, float) for s in sc)
    lab.store.set("if_chain.lpf_fc_hz", 1000.0)                                    # stale: the displayed figure and its registry entries are flagged
    assert p.evaluated_plots() == {} and p.traces() == () and all(e.stale for e in reg.entries() if e.source == "s7_iq")
    lab.settle()
    assert p.evaluated_plots() and not any(e.stale for e in reg.entries())


# ============================================================================================================ cost classes are declared and shown
@pytest.mark.parametrize("scope", SCOPES)
def test_the_block_bar_declares_the_cost_class_and_run_blocks_wait_for_run(scope):
    st = H.preset(H.SAW)                                                       # 20 090 samples: B7 / B8 / B9 are cost class 'run'
    lab = V.ScopeLab(scope, state=st, backend="manual", runner=H.SHARED)
    p = lab.panel
    cls = L.cost_class(p.block, st)
    assert cls == "run" and f"cost class: <b>{cls}</b>" in lab.ctrl.bars[p.block].cost.value
    lab.ctrl.start()
    lab.settle()
    assert p.status() == "NOT_COMPUTED" and p.block_overlay == "NOT COMPUTED"                # the 'run' class is never computed automatically
    assert all(s.view.widget.layout.display == "none" and not s.view.png for s in p.slots.values())
    first = p.initial_plot()                                                                   # the tab the panel opens on (scope 9: the range profile, not the raw matrix)
    assert "NOT COMPUTED" in H.html_text(p.slots[first].status_html.value) and "NOT COMPUTED" in H.html_text(p.derived_box.value)
    assert not lab.ctrl.bars[p.block].run_button.disabled and lab.ctrl.bars[p.block].run_button.description == "Run"
    lab.ctrl.bars[p.block].run_button.click()
    assert p.status() == "CURRENT" and p.fresh() and p.slots[first].view.widget.layout.display == ""
    auto = V.ScopeLab(scope, state=H.short_saw(), backend="manual", runner=H.SHARED)           # with a short record the same block is 'auto': button labelled 'Update'
    assert L.cost_class(auto.panel.block, H.short_saw()) == "auto" and auto.ctrl.bars[auto.panel.block].run_button.description == "Update"


# ============================================================================================================ the estimator rule on the screen
def test_simulated_truth_is_displayed_as_truth_next_to_the_estimate(lab9):
    p = lab9.panel
    pl = p.slots["s9_displacement"].plot
    assert pl.truth_after_estimates and [s.role for s in pl.series if s.name.startswith("simulated")] == ["truth"]
    labels = [t.get_text() for lg in V.build_plot_figure(pl).legends for t in lg.get_texts()]
    assert "estimated displacement" in labels and any(l.endswith("[simulated truth]") for l in labels)
    rows = {r["name"]: r for r in p.derived_table_rows()}
    assert rows["simulated_oscillation_frequency_hz"]["kind"] == "ground_truth" and rows["oscillation_frequency_hz"]["kind"] == "estimate"
    assert rows["oscillation_frequency_error_hz"]["kind"] == "indicator" and "EVALUATION ONLY" in rows["oscillation_frequency_error_hz"]["note"]
    assert "SIMULATED TRUTH" in p.derived_box.value and 'data-name="simulated_oscillation_amplitude_m"' in p.derived_box.value
    d = H.oracle_derived("S9", p.effective_state())                             # the values shown are an independent evaluation's (2 Hz, 3 cm of the scaled scene)
    assert rows["oscillation_frequency_hz"]["value"] == d["oscillation_frequency_hz"].value and rows["simulated_oscillation_frequency_hz"]["value"] == 2.0
    assert abs(rows["oscillation_frequency_hz"]["value"] - 2.0) < 1e-3 and abs(rows["displacement_amplitude_m"]["value"] - 0.03) < 1e-3
    c = p.effective_state().propagation.c_mps                                    # resolution versus grid: closed forms c / (2 B) and 1 / T_obs
    assert rows["range_resolution_m"]["value"] == pytest.approx(c / (2 * rows["bandwidth_effective_hz"]["value"]), rel=1e-12)
    assert rows["doppler_resolution_hz"]["value"] == pytest.approx(1.0 / rows["observation_time_s"]["value"], rel=1e-12)
    res = H.html_text(p.resolution_html.value)
    assert "Zero padding does not improve the physical resolution" in res and "Range cell" in res
    n0 = rows["range_bin_spacing_m"]["value"]
    st0 = lab9.store.state
    nfft = lab9.panel.control_rows["dsp.n_fft"]
    nfft.auto.value = False
    nfft.widget.value = 4096
    lab9.settle()
    lab9.ctrl.run("B9")
    r2 = {r["name"]: r for r in p.derived_table_rows()}
    assert r2["range_bin_spacing_m"]["value"] == pytest.approx(n0 / 4, rel=1e-12) and r2["range_resolution_m"]["value"] == rows["range_resolution_m"]["value"]   # the grid moves, the cell does not
    restore(lab9, st0)
    assert p.status() == "CURRENT"
