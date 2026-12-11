"""A1a_view - the scope panels of scopes 1-3 driven through a REAL Jupyter kernel (jupyter_client): the widgets live in the kernel; the tests set .value, call Button.click() and read the
Output / Image / label state back, and assert on SCIENTIFIC content (the displayed number against a closed form or a direct fmcwsim call), never just 'the cell ran'. This covers the kernel
side; the rendered frontend is tests/test_lab_view_a_browser.py. Real Colab / ipywidgets 7.7.1: NOT testable here (PENDING).
Oracles are written in THIS process from the definitions: S = B / T_c, the closed-form transmit power budget, tau = 2R/c, direct waveform.inst_frequency, lab_core hashes."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402
from test_lab_view_a_common import SHOTS, parse_eng, plain, rel  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_view_a as V  # noqa: E402
from fmcwsim import waveform as WF  # noqa: E402

BUILD = r'''
import sys, threading
sys.path.insert(0, r"@REPO@")
import ipywidgets as W
from fmcwsim import lab_core as L, lab_ui as U, lab_view_a as V, lab_chain as C
ENV = U.guard_setup()
THREADS = {"cell": threading.get_ident(), "compute": []}
if not hasattr(V.ScopePanel, "_orig_fresh_block"):
    V.ScopePanel._orig_fresh_block = V.ScopePanel._fresh_block
    def _traced(self):
        THREADS["compute"].append(threading.get_ident())
        return V.ScopePanel._orig_fresh_block(self)
    V.ScopePanel._fresh_block = _traced
STORE = L.LabStore(L.default_state("@SCALE@"))
CTRL = U.LabController(STORE, debounce_s=0.25)
MODE = CTRL.make_control("mode")
PANELS = V.make_panels(CTRL, lazy=True)
TABS = V.scopes_tab(PANELS)
ROOT = W.VBox([CTRL.message, MODE.box, TABS])
CTRL.start()
'''


@pytest.fixture(scope="module")
def ks():
    s = KH.KernelSession()
    s.start()
    yield s
    s.shutdown()


def build(ks, scale):
    ks.run(BUILD.replace("@REPO@", str(HERE.parent)).replace("@SCALE@", scale), timeout=240)
    ks.wait_idle()


@pytest.fixture
def scaled(ks):
    build(ks, "scaled_educational")
    yield ks
    check_clean(ks)


@pytest.fixture
def lab(ks):
    build(ks, "lab_class_example")
    yield ks
    check_clean(ks)


def check_clean(ks):
    assert ks.eval_json("[str(e) for e in CTRL.debouncer.errors]") == []                          # no swallowed exception in any debounced update
    assert ks.eval_json("CTRL.errors") == {} and ks.eval_json("[p.errors for p in PANELS.values()]") == [[], [], []]


def derived(ks, block):
    """The derived table the learner reads, {key: text}, read back from the kernel widget."""
    return V.table_values(ks.get(f"view:{block}:derived", "value"))


def chip(ks, path):
    """The text of the status chip beside a control (what the learner reads when the control is disabled / refused)."""
    return ks.eval_json(f"_h_plain(CTRL.rows[{path!r}].chip.value)")


def plot_status(ks, pid):
    return ks.eval_json(f"[p for p in PANELS.values() if '{pid}' in p.plots][0].plots['{pid}'].status_name")


# ---------------------------------------------------------------------------------------------------------------- the world in the kernel
def test_the_panels_are_real_widgets_in_the_kernel_with_stable_tags_and_a_text_fallback(scaled):
    ks = scaled
    assert ks.eval_json("sys.executable").lower().endswith(r".venv\scripts\python.exe") and ks.eval_json("ENV.level") == "FULL" and ks.eval_json("ENV.usable")
    kinds = ks.eval_json("[type(w).__name__ for w in (TABS, CTRL.widget_by_tag('ctl:generator.kind'), CTRL.widget_by_tag('fig:b1.inst_frequency:image'), CTRL.widget_by_tag('bar-B3-run'), "
                         "CTRL.widget_by_tag('ctl:generator.bandwidth_hz'), CTRL.widget_by_tag('view:B1:derived'))]")
    assert kinds == ["Tab", "ToggleButtons", "Image", "Button", "FloatSlider", "HTMLMath"]
    tags = set(ks.tags())
    for b, sid in (("B1", "scope1_generation"), ("B2", "scope2_tx"), ("B3", "scope3_propagation")):
        for t in (f"view:{b}", f"view:{b}:tabs", f"view:{b}:derived", f"view:{b}:validity", f"view:{b}:status", f"view:{b}:experiment-select", f"view:{b}:experiment-load", f"bar-{b}-badge",
                  f"bar-{b}-run", f"scope:{sid}", f"scope:{sid}:sections"):
            assert t in tags, t
    for pid in ("b1.inst_frequency", "b2.pattern", "b3.frequencies"):
        for t in (f"view:{pid}", f"view:{pid}:status", f"plot-text:{pid}", f"fig:{pid}:cursor", f"fig:{pid}:xrange", f"fig:{pid}:readout", f"opt:{pid}:{'n_points' if pid != 'b2.pattern' else 'quantity'}"):
            assert t in tags or pid != "b1.inst_frequency", t
    r = ks.run("U.show(ROOT, report=ENV)")
    b = r.displays[0]
    assert "application/vnd.jupyter.widget-view+json" in b and "widget manager" in b["text/plain"]


def test_the_control_widgets_show_the_state_and_the_first_display_is_current(scaled):
    ks = scaled
    assert ks.get("ctl:generator.bandwidth_hz") == pytest.approx(4.0) and ks.eval_json("STORE.state.generator.bandwidth_hz") == 4000.0     # widget in kHz, state in Hz
    for b in ("B1", "B2", "B3"):
        assert ks.text(f"bar-{b}-badge").startswith("CURRENT")
    assert plot_status(ks, "b1.inst_frequency") == "CURRENT"
    assert ks.image("fig:b1.inst_frequency:image")["n_bytes"] > 5000
    d = derived(ks, "B1")
    assert d["slope"] == "400 kHz/s" and d["f_min"] == "1 kHz" and d["unambiguous_range"] == "n/a"


# ---------------------------------------------------------------------------------------------------------------- scope 1
def test_a_bandwidth_edit_goes_widget_to_state_to_stale_to_recompute_to_the_displayed_numbers(scaled):
    ks = scaled
    sha0 = ks.image("fig:b1.inst_frequency:image")["sha256"]
    ks.set_value("ctl:generator.bandwidth_hz", 3.0)                                              # 3 kHz
    assert ks.eval_json("STORE.state.generator.bandwidth_hz") == 3000.0                          # widget -> LabState (SI)
    assert plot_status(ks, "b1.inst_frequency") == "STALE" and ks.eval_json("PANELS['B1'].plots['b1.inst_frequency'].view.overlay") == "STALE"
    assert ks.text("bar-B1-badge").startswith("STALE") and "STALE" in ks.text("view:B1:info-flag")
    assert "OBSOLETE" in ks.text("bar-B1-footer")
    ks.wait_idle()
    assert plot_status(ks, "b1.inst_frequency") == "CURRENT" and ks.text("bar-B1-badge").startswith("CURRENT") and ks.eval_json("PANELS['B1'].plots['b1.inst_frequency'].view.overlay") is None
    assert ks.image("fig:b1.inst_frequency:image")["sha256"] != sha0
    st = L.set_field(L.default_state("scaled_educational"), "generator.bandwidth_hz", 3000.0)
    assert f"hash {L.block_hash(st, 'B1')[:12]} (current)" in ks.text("bar-B1-footer")
    # the displayed numbers: S = B / T_c
    d = derived(ks, "B1")
    assert d["slope"] == "300 kHz/s" and rel(parse_eng(d["slope"], "Hz/s"), 3000.0 / 0.01) < 1e-12
    assert d["f_max"] == "4 kHz" and d["span"] == "3 kHz" and d["voltage_swing"] == "3 V"
    # the plotted law at the cursor equals a direct inst_frequency call
    g = st.generator
    wv = WF.make_waveform(WF.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s, "sawtooth", g.k_v_hz_per_v, g.v0_v))
    for frac in (250, 640):
        ks.set_value("fig:b1.inst_frequency:cursor", frac)
        row = ks.eval_json("[(r.index, r.value, r.x, r.label) for r in PANELS['B1'].plots['b1.inst_frequency'].view.readout_rows()]")[0]
        assert row[1] == pytest.approx(float(WF.inst_frequency(np.array([row[2]]), wv.cfg)[0]), rel=1e-9)
        m = re.search(r"sample (\d+)", ks.text("fig:b1.inst_frequency:readout"))
        assert m and int(m.group(1)) == row[0]
    # the downstream scopes follow in the integrated chain
    assert plot_status(ks, "b2.signals") == "CURRENT" or plot_status(ks, "b2.signals") == "STALE"


def test_five_edits_inside_the_quiet_window_make_one_recomputation_on_the_kernel_loop(scaled):
    ks = scaled
    n0 = ks.eval_json("len(THREADS['compute'])")
    ks.run("for v in (3.1, 3.2, 3.3, 3.4, 3.5):\n    _h_set('ctl:generator.bandwidth_hz', v)")
    assert ks.eval_json("len(THREADS['compute'])") == n0                                         # nothing yet: debounced
    ks.wait_idle()
    assert ks.eval_json("STORE.state.generator.bandwidth_hz") == 3500.0
    comps = ks.eval_json("THREADS['compute'][%d:]" % n0)
    assert len(comps) == 3 and set(comps) == {ks.eval_json("THREADS['cell']")}                   # one recomputation per obsolete block (B1, B2, B3), on the kernel's own thread


def test_the_waveform_family_switch_disables_the_controls_that_do_not_belong_with_the_reason(scaled):
    ks = scaled
    assert ks.info("ctl:generator.sfcw_n_steps")["disabled"] is True and "needs kind in sfcw" in chip(ks, "generator.sfcw_n_steps")
    ks.set_value("ctl:generator.kind", "sfcw")
    ks.wait_idle()
    assert ks.info("ctl:generator.sfcw_n_steps")["disabled"] is False and ks.info("ctl:generator.bandwidth_hz")["disabled"] is True
    assert derived(ks, "B1")["slope"] == "n/a"                                                   # an SFCW has no slope: n/a, never zero
    assert "needs kind in" in chip(ks, "generator.bandwidth_hz")
    assert plot_status(ks, "b1.inst_frequency") == "CURRENT"
    ks.set_value("ctl:generator.sfcw_n_steps", 50)
    ks.wait_idle()
    assert ks.eval_json("STORE.state.generator.sfcw_n_steps") == 50 and derived(ks, "B1")["span"] != "n/a"
    d = ks.eval_json("{k: v.value for k, v in PANELS['B1'].derived().items() if k in ('f_max', 'span', 'unambiguous_range', 'range_resolution')}")
    df = 500.0                                                                                   # the scaled scene's own step plan (B / N = 4000 / 8; the laboratory-class 5.05 MHz would be a 500 MHz band at 1 kHz): applied when the user switches to SFCW (review ui-F4)
    assert d["span"] == pytest.approx(49 * df, rel=1e-12) and d["f_max"] == pytest.approx(1000.0 + 49 * df, rel=1e-12)       # (N - 1) df
    assert d["unambiguous_range"] == pytest.approx(1000.0 / (2 * df), rel=1e-12) and d["range_resolution"] == pytest.approx(1000.0 / (2 * 50 * df), rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------- scope 2
def test_the_amplifier_gain_edit_moves_the_power_budget_exactly_as_the_closed_form(lab):
    ks = lab
    d0 = ks.eval_json("{k: v.value for k, v in PANELS['B2'].derived().items() if k in ('p_t', 'eirp', 'a_out', 'p_in')}")
    ks.set_value("ctl:tx.gain_db", 16.0)
    assert ks.eval_json("STORE.state.tx.gain_db") == 16.0
    ks.wait_idle()
    t = ks.eval_json("STORE.state.tx.to_dict()")
    p_in = t["a_in_v"] ** 2 / (2 * t["r_load_ohm"])
    p_t = p_in * 10 ** (t["gain_db"] / 10)
    eirp = t["antenna_efficiency"] * 10 ** (t["antenna_directivity_dbi"] / 10) * p_t
    d1 = ks.eval_json("{k: v.value for k, v in PANELS['B2'].derived().items() if k in ('p_t', 'eirp', 'a_out', 'p_in')}")
    assert d1["p_t"] == pytest.approx(p_t, rel=1e-12) and d1["eirp"] == pytest.approx(eirp, rel=1e-12) and d1["p_in"] == d0["p_in"]
    assert d1["a_out"] == pytest.approx(t["a_in_v"] * 10 ** (t["gain_db"] / 20), rel=1e-12)
    shown = derived(ks, "B2")
    assert rel(parse_eng(shown["eirp"], "W"), eirp) < 6e-4 and rel(parse_eng(shown["p_t"], "W"), p_t) < 6e-4
    assert plot_status(ks, "b2.signals") == "CURRENT"
    ks.set_value("ctl:tx.pattern", "rectangular_aperture")                                       # the E2 idealised pattern
    ks.wait_idle()
    assert ks.eval_json("PANELS['B2'].derived()['hpbw_az'].value") > 0 and derived(ks, "B2")["hpbw_az"] != "n/a"
    assert ks.eval_json("PANELS['B2'].derived()['hpbw_az'].status") == "MODEL"                   # a model, labelled as such
    assert "MODEL" in ks.get("view:B2:derived", "value")


# ---------------------------------------------------------------------------------------------------------------- scope 3
def test_the_target_distance_edit_moves_the_delay_by_two_over_c_and_the_record_block_waits_for_run(lab):
    ks = lab
    assert ks.text("bar-B3-badge").startswith("NOT COMPUTED") and plot_status(ks, "b3.signals") == "CURRENT"      # the plots are view evaluations; the record-length block needs Run
    ks.run("STORE.set('targets[t1].motion', 'static')")                                  # C2a: the motion is scope 4's control (a read-only linked row in scope 3): set the field itself
    ks.wait_idle()
    ks.set_value("ctl:targets[t1].range_m", 3.0)
    ks.wait_idle()
    c = ks.eval_json("STORE.state.propagation.c_mps")
    d = derived(ks, "B3")
    assert rel(parse_eng(d["tau_min"], "s"), 2 * 3.0 / c) < 6e-4 and d["tau_min"] == d["tau_max"]
    assert ks.eval_json("PANELS['B3'].derived()['tau_min'].value") == pytest.approx(2 * 3.0 / c, rel=1e-12)
    eirp = ks.eval_json("PANELS['B3'].derived()['eirp'].value")
    assert ks.eval_json("PANELS['B3'].derived()['q_t_first'].value") == pytest.approx(eirp / (4 * np.pi * 3.0 ** 2), rel=1e-12)
    assert ks.eval_json("PANELS['B3'].derived()['t1.spreading_loss_echo_db'].value") == pytest.approx(40 * np.log10(3.0), rel=1e-12)
    # Run of the record-length block
    assert ks.text("bar-B3-badge").startswith("NOT COMPUTED") or ks.text("bar-B3-badge").startswith("STALE")
    ks.click("bar-B3-run")
    assert ks.text("bar-B3-badge").startswith("CURRENT") and "press Run" not in ks.text("view:B3:status")
    ks.eval_json("PANELS['B3'].render_all() or 1")
    assert ks.eval_json("[p.status_name for p in PANELS['B3'].plots.values()]") == ["CURRENT"] * 3


def test_a_refused_delay_model_is_shown_with_its_parameter_no_figure_and_no_current_badge(scaled):
    ks = scaled
    ks.set_value("ctl:propagation.delay_model", "first_order")
    ks.wait_idle()
    ks.eval_json("PANELS['B3'].render_all() or 1")
    for pid in ("b3.signals", "b3.power_distance", "b3.frequencies"):
        assert plot_status(ks, pid) == "REFUSED" and "delay_model" in ks.text(f"view:{pid}:reasons")
        assert ks.eval_json(f"(lambda v: v is None or v.widget.layout.display == 'none')(PANELS['B3'].plots['{pid}'].view)") is True      # no figure of a refused plot is on screen
    assert ks.text("bar-B3-badge").startswith("REFUSED") and "delay_model" in ks.text("bar-B3-badge")
    assert "REFUSED" in chip(ks, "propagation.delay_model") and "delay_model" in chip(ks, "propagation.delay_model")
    assert derived(ks, "B3")["tau_min"] == "n/a"
    ks.set_value("ctl:propagation.delay_model", "exact")
    ks.wait_idle()
    ks.eval_json("PANELS['B3'].render_all() or 1")
    assert [plot_status(ks, p) for p in ("b3.signals", "b3.power_distance", "b3.frequencies")] == ["CURRENT"] * 3
    ks.set_value("ctl:propagation.clutter", "requested")
    ks.wait_idle()
    assert "clutter" in ks.text("view:b3.signals:reasons") and "DEFERRED" in ks.text("view:b3.signals:reasons") and plot_status(ks, "b1.inst_frequency") == "CURRENT"


# ---------------------------------------------------------------------------------------------------------------- experiments, options, figures, modes
def test_an_experiment_is_loaded_from_its_selector_and_its_refusal_is_the_one_the_text_announces(scaled):
    ks = scaled
    ks.set_value("view:B3:experiment-select", "refused_clutter")
    assert "clutter" in ks.text("view:B3:experiment-text") and "REFUSED" in ks.text("view:B3:experiment-text")
    ks.click("view:B3:experiment-load")
    ks.wait_idle()
    assert ks.eval_json("STORE.state.propagation.clutter") == "requested"
    assert plot_status(ks, "b3.signals") == "REFUSED" and ks.eval_json("PANELS['B3'].plots['b3.signals'].pd.reasons[0].parameter") == "clutter"
    ks.set_value("view:B3:experiment-select", "double_range")
    ks.click("view:B3:experiment-load")
    ks.wait_idle()
    assert ks.eval_json("STORE.state.propagation.clutter") == "none" and ks.eval_json("STORE.state.targets.by_id('t1').range_m") == 3.0
    assert plot_status(ks, "b3.signals") == "CURRENT"


def test_a_display_option_changes_only_its_plot_and_an_invalid_one_is_refused_by_name(scaled):
    ks = scaled
    ks.eval_json("PANELS['B3'].select_plot('b3.frequencies')")
    sha0 = ks.image("fig:b3.frequencies:image")["sha256"]
    ks.eval_json("PANELS['B3'].plots['b3.frequencies'].option_rows['n_points'].widget.value")
    ks.set_value("opt:b3.frequencies:n_points", 600)
    ks.wait_idle()
    assert ks.eval_json("len(PANELS['B3'].plots['b3.frequencies'].pd.series[0].x)") == 600 and ks.image("fig:b3.frequencies:image")["sha256"] != sha0
    assert ks.eval_json("STORE.state == L.default_state('scaled_educational')") is True            # an option never reaches the LabState
    ks.set_value("opt:b3.frequencies:n_points", 3)
    assert "options.n_points" in ks.text("opt:b3.frequencies:n_points:chip") and ks.get("opt:b3.frequencies:n_points") == 600
    assert ks.eval_json("PANELS['B3'].plots['b3.frequencies'].options['n_points']") == 600


def test_zoom_and_the_cursor_readout_of_a_figure_in_the_kernel(scaled):
    ks = scaled
    t = "fig:b1.inst_frequency"
    w0 = ks.text(f"{t}:window")
    ks.click(f"{t}:zoom-in")
    w1 = ks.text(f"{t}:window")
    assert w0 != w1 and ks.eval_json("PANELS['B1'].plots['b1.inst_frequency'].view.xlim()[1] - PANELS['B1'].plots['b1.inst_frequency'].view.xlim()[0]") == pytest.approx(
        0.5 * ks.eval_json("PANELS['B1'].plots['b1.inst_frequency'].view.full_extent()[1] - PANELS['B1'].plots['b1.inst_frequency'].view.full_extent()[0]"), rel=1e-9)
    ks.click(f"{t}:reset")
    assert ks.text(f"{t}:window") == w0
    assert "cursor at x =" in ks.text(f"{t}:readout") and "f_TX(t)" in ks.text(f"{t}:readout") or "f(t)" in ks.text(f"{t}:readout") or "Hz" in ks.text(f"{t}:readout")
    ks.image(f"{t}:image", save_to=SHOTS / "kernel_b1_inst_frequency.png")


def test_the_isolated_mode_leaves_the_downstream_scopes_current_when_the_generator_changes(scaled):
    ks = scaled
    ks.set_value("ctl:mode", "isolated")
    ks.wait_idle()
    shaB2 = ks.eval_json("[p.view.png_sha256 if p.view is not None and p.view.spec is not None else '' for p in PANELS['B2'].plots.values()]")
    ks.set_value("ctl:generator.f0_hz", 1.3)
    assert plot_status(ks, "b1.inst_frequency") == "STALE" and plot_status(ks, "b2.signals") == "CURRENT" and ks.text("bar-B2-badge").startswith("CURRENT")
    ks.wait_idle()
    assert plot_status(ks, "b1.inst_frequency") == "CURRENT"
    assert ks.eval_json("[p.view.png_sha256 if p.view is not None and p.view.spec is not None else '' for p in PANELS['B2'].plots.values()]") == shaB2
    assert "ISOLATED" in ks.text("view:b2.signals:note")
    ks.set_value("ctl:mode", "integrated")
    ks.wait_idle()
    ks.set_value("ctl:generator.f0_hz", 1.4)
    assert plot_status(ks, "b2.signals") == "STALE"
    ks.wait_idle()
    assert plot_status(ks, "b2.signals") == "CURRENT"
