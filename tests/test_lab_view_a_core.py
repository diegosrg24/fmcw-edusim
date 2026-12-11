"""A1a_view - construction, text, tables and figure data of the scope panels of scopes 1-3 (in-process; the widgets are REAL ipywidgets objects, the debouncer is run by hand).
What is verified: every control of the compute layer is a real widget bound to its LabState field with the lab_text_a effect text as its tooltip; the displayed derived-quantity table is the
compute layer's (and, for the headline quantities, the closed forms written from the definitions); the displayed validity conditions are lab_text_a's; the figures draw exactly the arrays of
PlotData; the pedagogical text is present and collapsed; the module has no numerical code and uses only the ipywidgets 7.7 API subset.
Oracles are INDEPENDENT of the code under test: closed forms (S = B/T_c, lambda = c/f_min, c/(2B), EIRP = eta D P_t, tau = 2R/c, Q = EIRP/(4 pi R^2)), direct fmcwsim calls, brute-force searches."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_lab_view_a_common import (BLOCK_OF, CA, L, T, U, V, World, parse_eng, plain, rel)  # noqa: E402
from fmcwsim import dsp_radar as DR  # noqa: E402
from fmcwsim import waveform as WF  # noqa: E402

SCOPES = CA.SCOPES


@pytest.fixture(scope="module")
def scaled():
    w = World("scaled_educational", lazy=False)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


@pytest.fixture(scope="module")
def lab():
    w = World("lab_class_example", lazy=False)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


@pytest.fixture(params=["scaled", "lab"])
def world(request, scaled, lab):
    w = scaled if request.param == "scaled" else lab
    w.reset()
    return w


# ---------------------------------------------------------------------------------------------------------------- the pure helpers
def test_format_value_uses_engineering_prefixes_and_says_n_a_for_a_missing_quantity():
    assert V.format_value(2.1475e9, "Hz") == "2.147 GHz" or V.format_value(2.1475e9, "Hz") == "2.148 GHz"
    assert V.format_value(2.1475e9, "Hz") == U.eng_format(2.1475e9, "Hz")
    assert V.format_value(25.25e9, "Hz/s") == "25.25 GHz/s"
    assert V.format_value(None, "Hz") == "n/a"                                       # a missing quantity is never a number
    assert V.format_value(True) == "True" and V.format_value("envelope", "1") == "envelope"
    assert V.format_value(5.0, "1") == "5"                                           # the unit '1' has no suffix
    assert V.format_value(0.05, "W/m^2") == "0.05 W/m^2"                              # units with an exponent take no prefix
    assert V.format_value((1.0, 2.0), "V") == "1 V, 2 V"


def test_derived_chip_uses_the_project_vocabulary_and_never_invents_a_status():
    for st in ("EVALUATED", "MODEL", "DERIVED_CONDITIONAL", "NOT_EVALUATED", "REFUSED", "NEEDS_RUN"):
        chip = V.derived_chip(st)
        assert st.replace("_", " ") in chip and "lab-chip" in chip
    assert V.derived_chip("REFUSED") != V.derived_chip("EVALUATED")
    assert U.STATUS_STYLE["REFUSED"][0] in V.derived_chip("REFUSED")                 # the lab_ui colour of the status
    assert U.STATUS_STYLE["NOT_COMPUTED"][0] in V.derived_chip("NEEDS_RUN")


def test_validity_summary_follows_the_text_vocabulary_hard_failure_is_refused_never_supported_on_a_policy_threshold():
    mk = lambda status, kind: T.ConditionResult("k", "name", kind, status, None, "", "", "")
    w, s = V.validity_summary([mk("SATISFIED", "HARD"), mk("NOT_SATISFIED", "HARD")])
    assert w == "REFUSED" and "1 satisfied, 1 not satisfied" in s and "not a certificate" in s
    w, _ = V.validity_summary([mk("SATISFIED", "HARD"), mk("NOT_SATISFIED", "MODEL")])
    assert w == "NOT_EVALUATED"
    w, _ = V.validity_summary([mk("SATISFIED", "ADVISORY"), mk("NOT_SATISFIED", "ADVISORY")])
    assert w == "NOT_EVALUATED"                                                      # a failed policy threshold is not evaluated as valid
    w, _ = V.validity_summary([mk("SATISFIED", "ADVISORY")])
    assert w == "DERIVED_CONDITIONAL"                                                # a satisfied policy threshold is conditional, NEVER supported / certified
    w, _ = V.validity_summary([mk("SATISFIED", "MODEL")])
    assert w == "MODEL" and w != "SUPPORTED"
    assert V.validity_summary([])[0] == "INFO"


def test_control_tooltip_is_the_effect_text_and_names_the_blocks_each_mode_makes_obsolete():
    for sid in SCOPES:
        for spec in CA.controls(sid):
            tip = V.control_tooltip(spec)
            eff = T.control_effect(spec.path)
            assert eff.here in tip and eff.downstream in tip
            integ = ", ".join(L.invalidated_blocks(spec.path, "integrated")) or "nothing"
            iso = ", ".join(L.invalidated_blocks(spec.path, "isolated")) or "nothing"
            assert f"integrated {integ}; isolated {iso}." in tip, (spec.path, tip[-120:])


# ---------------------------------------------------------------------------------------------------------------- construction
@pytest.mark.parametrize("scale", ["scaled_educational", "lab_class_example"])
def test_every_control_of_the_compute_layer_is_a_real_widget_bound_to_its_field(scale):
    w = World(scale, lazy=True)
    for sid in SCOPES:
        p = w.panels[BLOCK_OF[sid]]
        paths = CA.control_paths(sid, w.state)
        assert tuple(p.rows) == tuple(paths) or set(p.rows) == set(paths)
        for path in paths:
            row = p.rows[path]
            spec = [s for s in CA.controls(sid, w.state) if s.path == path][0]
            assert row.spec.path == path and row.spec.unit == spec.unit and row.spec.fmcw == spec.fmcw
            assert type(row.widget).__name__ in ("FloatText", "FloatSlider", "IntText", "Checkbox", "Dropdown", "ToggleButtons", "FloatLogSlider", "Text")
            assert w.ctrl.widget_by_tag(f"ctl:{path}") is row.widget                  # the harnesses find it by its stable tag
            # the widget shows what the state holds (display unit)
            cur = L.get_field(w.state, path)
            if cur is not None and row.spec.kind in ("float", "int") and row.auto is None:
                assert row.widget.value == pytest.approx(row.to_widget(cur), rel=1e-12)
            assert row.spec.tooltip.startswith(T.control_effect(path).here)
    for p in w.panels.values():
        for pid, pp in p.plots.items():
            assert w.ctrl.widget_by_tag(f"view:{pid}") is pp.widget
            assert w.ctrl.widget_by_tag(f"view:{pid}:question") is pp.question
        assert [pp.widget for pp in p.plots.values()] == list(p.tabs.children)
        assert p.tabs.get_title(0) == V.TAB_TITLES[list(p.plots)[0]]


def test_the_two_panels_that_share_a_field_show_one_widget_in_both():
    w = World("scaled_educational", lazy=True)
    r1, r2 = w.panels["B1"].rows["tx.a_in_v"], w.panels["B2"].rows["tx.a_in_v"]
    assert r1 is r2 and w.ctrl.rows["tx.a_in_v"] is r1                              # tx.a_in_v is a control of scopes 1 and 2
    assert w.panels["B2"].rows["targets[t1].azimuth_deg"] is w.ctrl.rows["targets[t1].azimuth_deg"]


def test_panels_refuse_a_foreign_block_and_a_missing_widget_stack_with_a_named_message(monkeypatch):
    w = World("scaled_educational", lazy=True, start=False)
    with pytest.raises(L.LabRefusal) as e:
        V.ScopePanel(w.ctrl, "B4")
    assert e.value.parameter == "block"
    monkeypatch.setattr(V, "W", None)                                               # no ipywidgets: a clear message, never a silent blank
    with pytest.raises(L.LabRefusal) as e:
        V.make_scope_panel("B1", w.ctrl)
    assert e.value.parameter == "ipywidgets" and "pip install" in str(e.value)


def test_the_pedagogical_text_is_present_collapsed_and_complete(world):
    for sid in SCOPES:
        p = world.panels[BLOCK_OF[sid]]
        text = T.get_scope_text(sid)
        top = U.find_tagged(p.header, f"scope:{sid}:top")
        assert text.title in top.value and "Objective." in top.value and "Scientific question." in top.value
        acc = U.find_tagged(p.header, f"scope:{sid}:sections")
        assert acc.selected_index is None                                            # collapsed
        titles = [acc.get_title(i) for i in range(len(acc.children))]
        for need in ("Equations", "Units and parameters", "Validity conditions", "Limitations", "References (paraphrase, source, pages)"):
            assert need in titles
        assert sum(t.startswith("Derivation:") for t in titles) == len(text.derivations)
        for pid, pp in p.plots.items():
            assert plain(pp.question.value).startswith("Question. " + plain(" ".join(U._text_items(text.plot(pid).question)))[:40])
            ex = U.find_tagged(pp.widget, f"plot-text:{pid}")
            assert ex is pp.explanation and ex.selected_index is None
            body = ex.children[0].value
            for _attr, label in U.PLOT_ITEMS:
                assert label in body                                                 # the seven items
            assert "7. Valid and unsupported conclusions" in body
        exp = U.find_tagged(p.widget, f"view:{p.block}:experiments")
        assert exp.selected_index is None and len(T.EXPERIMENTS[sid]) == len(p.experiment_select.options)


def test_the_status_of_a_fresh_world_is_current_everywhere_and_the_bars_declare_their_cost_class(scaled, lab):
    scaled.reset()
    lab.reset()
    assert set(scaled.plot_status().values()) == {"CURRENT"} and set(scaled.status().values()) == {"CURRENT"}
    assert {k: v for k, v in lab.status().items()} == {"B1": "CURRENT", "B2": "CURRENT", "B3": "NOT_COMPUTED"}    # the lab-class record-length B3 is cost class run
    assert set(lab.plot_status().values()) == {"CURRENT"}                                                      # the scope-3 plots are view evaluations (auto)
    for w in (scaled, lab):
        for b in ("B1", "B2", "B3"):
            cls, est = w.ctrl.block_cost(b)
            assert f"cost class: <b>{cls}</b>" in w.ctrl.bars[b].cost.value
        for p in w.panels.values():
            for pp in p.plots.values():
                assert pp.pd.cost_class == "auto" and pp.pd.elapsed_s < L.AUTO_BUDGET_S


# ---------------------------------------------------------------------------------------------------------------- the figures draw the arrays of PlotData
def test_every_figure_is_the_figure_spec_of_the_compute_layer_data(world):
    for p in world.panels.values():
        for pid, pp in p.plots.items():
            pd = p.plot_data(pid)
            assert pd.is_current and pp.pd.state_hash == pd.state_hash == CA.plot_hash(pid, world.state)
            shown = pp.view.spec
            want = CA.figure_spec(pd)
            assert shown.plot_id == pid == want.plot_id and shown.xlabel == want.xlabel and shown.x_log == want.x_log
            sl, wl = shown.lines(), want.lines()
            assert [l.label for l in sl] == [l.label for l in wl] and [l.transform for l in sl] == [l.transform for l in wl]
            for a, b in zip(sl, wl):
                assert np.array_equal(a.trace.x, b.trace.x) and np.array_equal(a.trace.y, b.trace.y, equal_nan=True)
            # and these are the series of the plot (the arrays of the block result)
            real = [s for s in pd.series]
            assert all(any(np.array_equal(l.trace.y, s.y, equal_nan=True) for l in sl) for s in real)
            assert pp.view.overlay is None and pp.view.png and pp.view.image.value == pp.view.png


def test_the_cursor_readout_of_every_figure_is_the_nearest_sample_of_every_visible_trace(world):
    for pid in ("b1.inst_frequency", "b2.signals", "b3.frequencies"):
        p = world.panels[BLOCK_OF[T.scope_text_of_plot(pid).scope_id]]
        pp = p.plots[pid]
        pd = p.plot_data(pid)
        v = pp.view
        v.set_cursor(0.37)
        x = v.cursor_x
        rows = {r.label: r for r in v.readout_rows()}
        for s in pd.series:
            j = int(np.argmin(np.abs(s.x - x)))                                       # brute-force nearest sample (no interpolation)
            r = rows[s.name]
            assert r.index == j and r.x == s.x[j]
            val = float(s.values()[j])
            assert r.value == pytest.approx(val, rel=1e-12, abs=1e-300) or (np.isnan(val) and np.isnan(r.value))
        txt = plain(v.readout_html.value)
        assert "cursor at x =" in txt and all(s.name in txt for s in pd.series)
        # a hidden trace leaves the readout
        name = pd.series[0].name
        v.set_visible(name, False)
        assert name not in [r.label for r in v.readout_rows()]
        v.set_visible(name, True)


def test_zoom_pan_and_reset_act_on_the_displayed_figures_and_keep_the_data(scaled):
    scaled.reset()
    pp = scaled.panels["B1"].plots["b1.inst_frequency"]
    v = pp.view
    lo, hi = v.full_extent()
    # the cursor is clamped into the window when zoom / pan move the window away from it (documented FigureView behaviour), so "reset gives the same picture" holds only for a cursor that
    # stays inside every window used here: start from the centre (an earlier test of this module leaves it at 0.37; the module-scoped world keeps cursors between tests)
    v.set_cursor(0.5)
    sha0 = v.png_sha256
    v.zoom(4.0)
    x0, x1 = v.xlim()
    assert (x1 - x0) == pytest.approx((hi - lo) / 4.0, rel=1e-9) and v.png_sha256 != sha0
    v.pan(0.25)
    assert v.xlim()[0] > x0
    v.reset()
    assert v.xlim() == (lo, hi) and v.png_sha256 == sha0                            # the same data, the same picture
    v.set_xrange(lo, 0.5 * (lo + hi))
    assert v.xlim()[1] == pytest.approx(0.5 * (lo + hi))
    v.reset()


def test_the_trace_registry_publishes_every_visible_trace_and_flags_stale_ones(scaled):
    scaled.reset()
    reg = scaled.ctrl.registry
    ents = reg.entries()
    for p in scaled.panels.values():
        for pid, pp in p.plots.items():
            got = sorted(e.label for e in ents if e.plot_id == pid)
            assert got == sorted(l.label for l in pp.view.spec.lines()) and all(not e.stale for e in ents if e.plot_id == pid)
            assert all(e.source == pid for e in ents if e.plot_id == pid)
    scaled.store.set("generator.bandwidth_hz", 3000.0)                                # before the debounce: obsolete, so flagged for the oscilloscope too
    assert all(e.stale for e in reg.entries() if e.plot_id == "b1.inst_frequency")
    scaled.settle()
    assert all(not e.stale for e in reg.entries())
    scaled.reset()


# ---------------------------------------------------------------------------------------------------------------- derived quantities and validity
def test_the_displayed_derived_table_is_the_compute_layer_row_for_row(world):
    for sid in SCOPES:
        p = world.panels[BLOCK_OF[sid]]
        want = CA.derived_quantities(sid, world.state, p.display_results())
        shown = V.table_values(p.derived_widget.value)
        assert list(shown) == [r["key"] for r in V.derived_rows(sid, want)] and set(shown) == set(want)
        assert set(CA.DERIVED_KEYS[sid]) <= set(shown)                                # every quantity of the text module is listed, none is absent
        spec_keys = [sp.key for sp in T.DERIVED[sid]]
        assert list(shown)[:len(spec_keys)] == spec_keys                              # in the order of the text module (its names and symbols), the extras and the per-target rows after
        rows = {r["key"]: r for r in V.derived_rows(sid, want)}
        for k, d in want.items():
            assert shown[k] == V.format_value(d.value, d.unit)
            if d.value is None:
                assert shown[k] == "n/a" and d.status in ("NOT_EVALUATED", "REFUSED")   # a quantity that does not exist is n/a with its status, never a number
            elif isinstance(d.value, float) and d.unit not in ("1",) and "^" not in d.unit and d.unit not in ("dBm", "dBi", "dB", "rad", "deg"):
                assert rel(parse_eng(shown[k], d.unit), d.value) < 6e-4, (k, shown[k], d.value)       # four significant digits: DERIVED bound 5e-4 (+ margin)
            assert rows[k]["status"] == d.status
        html_ = p.derived_widget.value
        for k, d in want.items():
            assert re.search(rf'data-name="{re.escape(k)}".*?lab-chip-{d.status}', html_, re.S), (k, d.status)
        names = {sp.key: sp.name for sp in T.DERIVED[sid]}
        for k in CA.DERIVED_KEYS[sid]:
            assert names[k] in plain(html_)
        assert p.derived() == dict(want)


def test_the_headline_derived_values_equal_the_closed_forms_scope_1(lab):
    lab.reset()
    d = lab.panels["B1"].derived()
    g, c = lab.state.generator, lab.state.propagation.c_mps
    w = WF.make_waveform(WF.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, 0.0, "sawtooth", g.k_v_hz_per_v, 0.0))
    assert d["slope"].value == pytest.approx(g.bandwidth_hz / g.chirp_s, rel=1e-12)                      # S = B / T_c = 25.25 GHz/s
    assert d["f_min"].value == g.f0_hz and d["f_max"].value == g.f0_hz + g.bandwidth_hz and d["t_rep"].value == pytest.approx(g.chirp_s)
    assert d["wavelength"].value == pytest.approx(c / g.f0_hz, rel=1e-12)
    assert d["range_resolution"].value == pytest.approx(c / (2.0 * g.bandwidth_hz), rel=1e-12)
    assert d["voltage_swing"].value == pytest.approx(g.bandwidth_hz / g.k_v_hz_per_v, rel=1e-12) and d["bt_product"].value == pytest.approx(g.bandwidth_hz * g.chirp_s)
    assert d["f_min"].value == float(w.f_min) and d["span"].value == float(w.bandwidth)
    assert d["unambiguous_range"].value is None and d["unambiguous_range"].status == "NOT_EVALUATED"   # a sweep has no stepped-frequency range alias
    assert d["wavelength"].value == pytest.approx(float(DR.wavelength(float(w.f_min), c)), rel=1e-15)
    shown = V.table_values(lab.panels["B1"].derived_widget.value)
    assert shown["slope"] == "25.25 GHz/s" and shown["unambiguous_range"] == "n/a"


def test_the_headline_derived_values_equal_the_closed_forms_scope_2(lab):
    lab.reset()
    t = lab.state.tx
    d = lab.panels["B2"].derived()
    p_in = t.a_in_v ** 2 / (2.0 * t.r_load_ohm)
    p_t = p_in * 10.0 ** (t.gain_db / 10.0)
    eirp = t.antenna_efficiency * 10.0 ** (t.antenna_directivity_dbi / 10.0) * p_t
    assert d["p_in"].value == pytest.approx(p_in, rel=1e-12) and d["p_t"].value == pytest.approx(p_t, rel=1e-12)
    assert d["a_out"].value == pytest.approx(t.a_in_v * 10.0 ** (t.gain_db / 20.0), rel=1e-12)
    assert d["p_rad"].value == pytest.approx(t.antenna_efficiency * p_t, rel=1e-12) and d["p_loss"].value == pytest.approx((1 - t.antenna_efficiency) * p_t, rel=1e-12)
    assert d["eirp"].value == pytest.approx(eirp, rel=1e-12) and d["eirp_dbm"].value == pytest.approx(10 * np.log10(eirp / 1e-3), rel=1e-12)
    assert d["gain_t_dbi"].value == pytest.approx(t.antenna_directivity_dbi + 10 * np.log10(t.antenna_efficiency), rel=1e-12)
    assert V.table_values(lab.panels["B2"].derived_widget.value)["eirp"] == "1.437 W"
    assert d["d_pattern_dbi"].value is None and "none" in d["d_pattern_dbi"].note             # no pattern selected: no angular quantity, said so
    # the displayed numbers move with the control (the 3 dB step): amplifier gain +3 dB doubles the power budget
    lab.panels["B2"].rows["tx.gain_db"].widget.value = 16.0
    lab.settle()
    d2 = lab.panels["B2"].derived()
    assert d2["p_t"].value / d["p_t"].value == pytest.approx(10 ** 0.3, rel=1e-12) and d2["eirp"].value == pytest.approx(eirp * 10 ** 0.3, rel=1e-12)
    lab.reset()


def test_the_headline_derived_values_equal_the_closed_forms_scope_3(lab):
    lab.reset()
    st = lab.state
    for path, v in (("targets[t1].motion", "static"), ("targets[t1].range_m", 3.0)):
        lab.store.set(path, v)
    lab.settle()
    d = lab.panels["B3"].derived()
    c, R = st.propagation.c_mps, 3.0
    eirp = d["eirp"].value
    assert d["tau_min"].value == pytest.approx(2.0 * R / c, rel=1e-12) and d["tau_max"].value == pytest.approx(2.0 * R / c, rel=1e-12)       # round trip delay, once
    assert d["q_t_first"].value == pytest.approx(eirp / (4 * np.pi * R ** 2), rel=1e-12)                                                  # one-way spreading, once
    assert d["r_first"].value == R and d["f_d_peak"].value == pytest.approx(0.0, abs=1e-12)
    t1 = d["t1.spreading_loss_one_way_db"].value
    assert d["t1.spreading_loss_echo_db"].value == pytest.approx(2.0 * t1, rel=1e-12) and t1 == pytest.approx(20 * np.log10(R / 1.0), rel=1e-12)  # the echo has TWO spreading steps
    assert d["t1.echo_minus_tx_hz"].value == pytest.approx(-(lab.state.generator.bandwidth_hz / lab.state.generator.chirp_s) * 2.0 * R / c, rel=1e-9)   # -S tau (project sign)
    assert "tau_min" in V.table_values(lab.panels["B3"].derived_widget.value)
    lab.reset()


def test_the_validity_conditions_shown_are_the_text_layer_evaluation_of_the_displayed_configuration(world):
    for sid in SCOPES:
        p = world.panels[BLOCK_OF[sid]]
        want = T.evaluate_validity(sid, world.state)
        assert p.validity() == tuple(want)
        assert p.validity_widget.value == T.validity_html(want)
        assert len(want) >= 6 and all(r.name in plain(p.validity_widget.value) for r in want)
        worst, sentence = V.validity_summary(want)
        txt = plain(p.validity_chip.value)
        assert sentence in txt and "not a certificate" in txt


def test_a_configuration_change_moves_the_validity_table_with_the_engine_boundary(lab):
    lab.reset()
    p = lab.panels["B1"]
    base = {r.key: r.status for r in p.validity()}
    assert base["view_sampling"] == "SATISFIED" and p.plots["b1.signal"].status_name == "CURRENT"
    row = p.rows["generator.spectrum_fs_hz"]
    row.widget.value = row.to_widget(1.0e8)                                          # 100 MHz < 2 x 252.5 MHz: the window aliases the envelope
    lab.settle()
    now = {r.key: r.status for r in p.validity()}
    assert now["view_sampling"] == "NOT_SATISFIED" and {k for k in now if now[k] != base[k]} >= {"view_sampling"}
    assert {r.key: r.status for r in T.evaluate_validity("scope1_generation", lab.state)} == now
    # the engine refuses the same configuration, naming the same parameter: the predicate and the figure agree
    assert p.plots["b1.signal"].status_name == "REFUSED" and "fs_hz" in plain(p.plots["b1.signal"].reasons.value)
    chips = plain(p.validity_widget.value)
    assert "REFUSED" in chips or "NOT EVALUATED" in chips
    lab.reset()


# ---------------------------------------------------------------------------------------------------------------- scope-1 banner (RF versus equivalent baseband)
def test_the_scope_1_banner_distinguishes_rf_from_the_equivalent_baseband(lab):
    lab.reset()
    p = lab.panels["B1"]
    b = plain(p.banner.value)
    fc = lab.panels["B1"].derived()["reference_carrier"].value
    assert "Equivalent baseband (complex envelope)" in b and U.eng_format(fc, "Hz") in b and "carrier is NOT in the data" in b
    p.rows["generator.spectrum_representation"].widget.value = "rf"
    lab.settle()
    assert "RF representation" in plain(p.banner.value) and "Equivalent baseband" not in plain(p.banner.value)
    # lab-class RF at the default 2 GHz window is refused by the engine with the named parameter fs_hz
    assert p.plots["b1.signal"].status_name == "REFUSED" and "fs_hz" in plain(p.plots["b1.signal"].reasons.value)
    p.rows["generator.spectrum_representation"].widget.value = "baseband"
    lab.settle()
    assert "baseband" in plain(p.banner.value).lower() and p.plots["b1.signal"].status_name == "CURRENT"
    lab.reset()


# ---------------------------------------------------------------------------------------------------------------- the module has no numerical code
def test_the_view_module_contains_no_numerical_engine_and_uses_only_the_widget_api_subset():
    src = (Path(V.__file__)).read_text(encoding="utf-8")
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
    for bad in ("scipy", "np.fft", "rfft", "np.convolve", "np.sin(", "np.cos(", "np.exp(", "np.log10(", "np.sqrt(", "np.linspace(", "np.arange(", "np.interp", "import math", "np.angle",
                "lfilter", "np.polyfit", "np.mean(", "np.sum("):
        assert bad not in code, bad
    classes = set(re.findall(r"\bW\.([A-Z][A-Za-z0-9]+)\b", src))
    allowed = {"Accordion", "Button", "Checkbox", "Dropdown", "FloatText", "HBox", "HTML", "HTMLMath", "IntText", "Tab", "VBox"}              # all exist in ipywidgets 7.7 and 8.x
    assert classes <= allowed, classes - allowed
    assert "ipympl" not in src and "plotly" not in src and "%matplotlib" not in src
    assert set(V.__all__) >= {"ScopePanel", "make_panels", "make_scope_panel", "scopes_tab"}


def test_scopes_tab_titles_and_module_vocabulary():
    w = World("scaled_educational", lazy=True)
    tab = V.scopes_tab(w.panels)
    assert [tab.get_title(i) for i in range(3)] == [V.SCOPE_TAB_TITLES[b] for b in ("B1", "B2", "B3")] and all(len(V.SCOPE_TAB_TITLES[b]) <= 20 for b in V.BLOCKS_A)       # short: a long title is cut by the tab bar
    assert all(V.SCOPE_TITLES[b].startswith(f"Scope {b[1]} -") for b in V.BLOCKS_A)
    assert V.SCOPE_OF_BLOCK == {"B1": "scope1_generation", "B2": "scope2_tx", "B3": "scope3_propagation"} and V.BLOCKS_A == ("B1", "B2", "B3")
    assert set(V.TAB_TITLES) == {pid for pids in CA.PLOT_IDS.values() for pid in pids} == {pid for s in T.SCOPE_IDS for pid in [p.plot_id for p in T.get_scope_text(s).plots]}
    for grp in V.CONTROL_GROUPS.values():
        for _title, paths in grp:
            assert all(p in {s.path for sid in SCOPES for s in CA.controls(sid, L.default_state())} for p in paths), paths
    assert V.LABEL == "SYNTHETIC" and "NOT TESTED" in V.VALIDITY_NOTE


def test_the_plot_notes_of_the_compute_layer_are_on_the_page_not_only_in_the_record(world):
    for p in world.panels.values():
        for pid, pp in p.plots.items():
            html_ = pp.note.value
            for n in pp.pd.notes:
                assert V._esc(n) in html_, (pid, n[:60])                                 # the assumptions of the model (linear amplifier, pattern none is not isotropic ...) are visible
    p2 = world.panels["B2"].plots["b2.pattern"]
    assert "NOT an isotropic antenna" in plain(p2.note.value) or "not an isotropic" in plain(p2.note.value).lower()


def test_controls_have_a_wide_label_column_and_a_control_voltage_is_offered_in_volts(world):
    for p in world.panels.values():
        for path, row in p.rows.items():
            assert row.spec.label_px == V.LABEL_PX
    r = world.panels["B1"].rows["generator.v0_v"]
    assert r.spec.display_unit == "V" and r.spec.scale == 1.0 and r.widget.value == L.get_field(world.state, "generator.v0_v")
    assert "V" == plain(r.unit_html.value)


def test_every_figure_update_happens_with_the_ui_lock_held(scaled, monkeypatch):
    """The callbacks of a widget edited in a real browser run on a 'subshell' thread, the debounced updates on the main thread: all figure mutations must be serialised by UI_LOCK."""
    w = scaled
    w.reset()
    held = []
    for name in ("_render", "set_overlay", "set_spec"):
        orig = getattr(U.FigureView, name)

        def spy(self, *a, _orig=orig, _n=name, **k):
            held.append((_n, V.UI_LOCK._is_owned()))
            return _orig(self, *a, **k)
        monkeypatch.setattr(U.FigureView, name, spy)
    row = w.panels["B1"].rows["generator.bandwidth_hz"]
    row.widget.value = row.widget.value * 0.6                 # a state change: STALE flags, then the debounced redraw
    w.settle()
    w.panels["B3"].rows["propagation.delay_model"].widget.value = "first_order"          # a refusal: figures hidden
    w.settle()
    w.panels["B3"].rows["propagation.delay_model"].widget.value = "exact"
    w.settle()
    assert len(held) >= 6 and all(ok for _n, ok in held), [h for h in held if not h[1]]
    w.reset()


def test_the_panels_survive_widget_callbacks_arriving_on_another_thread_while_updates_run():
    """What the real frontend does (ipykernel 7 subshells): edits come in on one thread while the debounced updates are flushed on another. No exception, and the end state is current."""
    import threading
    import time
    w = World("scaled_educational", lazy=True)
    errs = []
    stop = threading.Event()

    def editor():
        try:
            vals = [0.9, 0.7, 0.5, 0.7, 1.0]
            for v in vals:
                w.store.set("generator.bandwidth_hz", 4000.0 * v)
                w.store.set("propagation.delay_model", "first_order" if v == 0.5 else "exact")
        except Exception as exc:                                                    # noqa: BLE001 - reported by the assertion below
            errs.append(repr(exc))
        finally:
            stop.set()

    def flusher():
        try:
            while not stop.is_set():
                w.ctrl.debouncer.flush()
                time.sleep(0.005)
        except Exception as exc:                                                    # noqa: BLE001
            errs.append(repr(exc))

    th = [threading.Thread(target=editor), threading.Thread(target=flusher)]
    for t in th:
        t.start()
    for t in th:
        t.join(timeout=300)
    assert errs == [] and all(not t.is_alive() for t in th)
    w.settle()
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())
    assert w.state.propagation.delay_model == "exact" and w.state.generator.bandwidth_hz == 4000.0
    for p in w.panels.values():
        p.render_all()
    assert set(w.plot_status().values()) == {"CURRENT"} and set(w.status().values()) == {"CURRENT"}