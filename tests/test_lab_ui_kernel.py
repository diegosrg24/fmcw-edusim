"""A0b - the lab UI driven through a REAL Jupyter kernel (jupyter_client): the widgets live in the kernel; the tests set .value, call Button.click() and read the Output / Image / label
state back, and assert on SCIENTIFIC content (the plotted law against a direct fmcwsim call, the stale / current state against lab_core's hashes), never just 'the cell ran'.
This covers the kernel side only; the rendered frontend is tests/test_lab_browser_ui_demo.py. Real Colab / ipywidgets 7.7.1: NOT testable here (PENDING).
Oracles: direct fmcwsim.waveform / wave_spectrum calls with identical configuration, lab_core's block hashes computed in THIS process, brute-force nearest-sample search."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import wave_spectrum as WS  # noqa: E402
from fmcwsim import waveform as WF  # noqa: E402

SHOTS = HERE.parent / "build_lab" / "A0b" / "screens"


@pytest.fixture(scope="module")
def ks():
    s = KH.KernelSession()
    s.start()
    s.run(KH.demo_cells()[0])
    yield s
    s.shutdown()


@pytest.fixture
def demo(ks):
    ks.run(KH.DEMO_BUILD, timeout=180)
    yield ks
    assert ks.eval_json("[str(e) for e in CTRL.debouncer.errors]") == []        # no swallowed exception in any debounced update
    assert ks.eval_json("CTRL.errors") == {}


def badge(ks, b):
    return ks.text(f"bar-{b}-badge")


def f_inst_oracle(bw_hz, kind="sawtooth", f0=2.1475e9, tc=20e-3, kv=101e6):
    """Independent: the demo draws 2 repetitions on 4000 samples; this recomputes them with direct fmcwsim calls."""
    cfg = WF.ChirpConfig(f0, bw_hz, tc, 0.0, kind, kv, 0.0)
    T = 2.0 * (tc if kind == "sawtooth" else 2 * tc)
    t = WF.time_axis(T, 4000.0 / T)
    return t, WF.inst_frequency(t, cfg)


# ---------------------------------------------------------------------------------------------------------------- the harness itself
def test_the_kernel_is_this_venv_and_widgets_are_real_objects(demo):
    ks = demo
    assert ks.eval_json("sys.executable") .lower().endswith(r".venv\scripts\python.exe")
    assert ks.eval_json("[type(w).__name__ for w in (ROOT, CTRL.widget_by_tag('ctl:generator.kind'), CTRL.widget_by_tag('fig:b1:image'), CTRL.widget_by_tag('bar-B2-run'))]") == [
        "VBox", "Dropdown", "Image", "Button"]
    assert ks.eval_json("ENV.level") == "FULL" and ks.eval_json("ENV.usable")
    tags = ks.tags()
    for t in ("ctl:generator.bandwidth_hz", "ctl:generator.kind", "ctl:targets[t1].enabled", "bar-B1-badge", "bar-B2-run", "fig:b1:image", "fig:b1:cursor", "fig:b1:xrange", "targets-add",
              "targets-reference", "reset-button", "plot-text:demo.b1", "scope:demo"):
        assert t in tags, t
    assert ks.find_by_description("kind")["type"] == "Dropdown"
    with pytest.raises(AssertionError):
        ks.run("_h_find(tag='nope')")                                            # an unknown tag is an error naming the known tags
    assert ks.execute("1/0").error["ename"] == "ZeroDivisionError"


def test_show_displays_the_widget_with_a_text_fallback(demo):
    r = demo.run("U.show(ROOT, report=ENV)")
    b = r.displays[0]
    assert "application/vnd.jupyter.widget-view+json" in b and "widget manager" in b["text/plain"]
    assert b["application/vnd.jupyter.widget-view+json"]["model_id"] == demo.eval_json("ROOT.model_id")
    # ui-A0b-F03: the cell `U.show(ROOT, report=ENV)` rendered the laboratory TWICE (one display_data + one execute_result from the returned widget's repr)
    assert len(r.displays) == 1 and len(r.widget_views) == 1, [list(d) for d in r.displays]
    assert len(demo.run("_ = U.show(ROOT, report=ENV)").widget_views) == 1
    assert demo.eval_json("U.show(ROOT, report=ENV) is None")


def test_output_widget_content_and_labels_are_readable_back(demo):
    ks = demo
    r = ks.run("import ipywidgets as _W\nOUT = _W.Output()\nCTRL._reg(OUT, 'probe-output')\nwith OUT:\n    print('hello from the kernel')\n    display({'text/plain': 'second line'}, raw=True)")
    assert "hello from the kernel" in r.stdout and any(d.get("text/plain") == "second line" for d in r.displays)     # Output content is part of the execution's outputs here
    assert ks.info("probe-output")["type"] == "Output"
    assert ks.text("bar-B1-title") == "B1 Generator / VCO" and ks.info("ctl:generator.kind")["type"] == "Dropdown"
    assert ks.info("ctl:generator.kind")["description"] == "kind" and ks.info("bar-B1-run")["description"] == "Update"


# ---------------------------------------------------------------------------------------------------------------- value -> callback -> state -> stale -> recompute
def test_slider_value_change_updates_the_state_marks_stale_and_recomputes_the_displayed_law(demo):
    ks = demo
    assert badge(ks, "B1").startswith("CURRENT") and ks.get("ctl:generator.bandwidth_hz") == 505.0
    sha0 = ks.image("fig:b1:image")["sha256"]
    ks.set_value("ctl:generator.bandwidth_hz", 300.0)                              # the slider shows MHz
    assert ks.eval_json("STORE.state.generator.bandwidth_hz") == 3.0e8             # widget -> LabState (SI)
    assert badge(ks, "B1").startswith("STALE") and badge(ks, "B2").startswith("NOT COMPUTED")
    assert "OBSOLETE" in ks.text("bar-B1-footer")
    assert ks.eval_json("V1.overlay") == "STALE" and ks.eval_json("V1.stale")
    ks.wait_idle()
    assert badge(ks, "B1").startswith("CURRENT") and ks.eval_json("V1.overlay") is None
    assert ks.image("fig:b1:image")["sha256"] != sha0
    # the footer carries the hash of exactly this configuration (computed here, independently)
    st = L.set_field(L.default_state("lab_class_example"), "generator.bandwidth_hz", 3.0e8)
    assert f"hash {L.block_hash(st, 'B1')[:12]} (current)" in ks.text("bar-B1-footer")
    # the plotted law is the VCO law of the new bandwidth: the readout at the cursor equals a direct inst_frequency call
    t, f = f_inst_oracle(3.0e8)
    ks.set_value("fig:b1:cursor", 750)
    x0, x1 = 0.0, float(t[-1])
    cx = 0.75 * (x1 - x0)
    j = int(np.argmin(np.abs(t - cx)))
    m = re.search(r"([0-9.]+) GHz", ks.text("fig:b1:readout"))
    assert m and abs(float(m.group(1)) * 1e9 - f[j]) <= 6e-4 * f[j]               # 4 significant digits
    assert f"sample {j}" in ks.text("fig:b1:readout")


def test_five_edits_inside_the_quiet_window_cause_exactly_one_recomputation(demo):
    ks = demo
    n0 = ks.eval_json("CALLS['B1']")
    ks.run("for v in (310.0, 320.0, 330.0, 340.0, 350.0):\n    _h_set('ctl:generator.bandwidth_hz', v)")
    assert ks.eval_json("CALLS['B1']") == n0                                        # nothing yet: debounced
    ks.wait_idle()
    assert ks.eval_json("CALLS['B1']") == n0 + 1 and ks.eval_json("STORE.state.generator.bandwidth_hz") == 3.5e8
    # three separate executions inside 0.3 s are still one recomputation
    ks.set_value("ctl:generator.bandwidth_hz", 400.0)
    ks.set_value("ctl:generator.bandwidth_hz", 410.0)
    ks.set_value("ctl:generator.bandwidth_hz", 420.0)
    ks.wait_idle()
    assert ks.eval_json("CALLS['B1']") == n0 + 2
    # the debounced update ran on the kernel's own thread (asyncio loop), not a timer thread
    assert ks.eval_json("set(THREADS['compute'][1:]) == {THREADS['cell']}") is True


def test_the_run_class_block_waits_for_the_run_button_and_never_shows_a_stale_result_as_current(demo):
    ks = demo
    assert badge(ks, "B2").startswith("NOT COMPUTED") and ks.eval_json("CALLS['B2']") == 0
    assert ks.eval_json("V2.overlay") == "NOT COMPUTED" and "cost class: run" in ks.text("bar-B2-cost")
    ks.set_value("ctl:generator.bandwidth_hz", 400.0)
    ks.wait_idle()
    assert ks.eval_json("CALLS['B2']") == 0                                         # B2 is 'run': the change does not compute it
    ks.click("bar-B2-run")
    assert ks.eval_json("CALLS['B2']") == 1 and badge(ks, "B2").startswith("CURRENT") and ks.eval_json("V2.overlay") is None
    sha_b2 = ks.image("fig:b2:image", save_to=SHOTS / "kernel_b2_current.png")["sha256"]
    st = L.set_field(L.default_state("lab_class_example"), "generator.bandwidth_hz", 4.0e8)
    assert f"hash {L.block_hash(st, 'B2')[:12]} (current)" in ks.text("bar-B2-footer")
    # scientific content of the Run result: the spectrum at the cursor equals a direct wave_spectrum call with the same configuration
    w = WF.make_waveform(WF.ChirpConfig(2.1475e9, 4.0e8, 20e-3, 0.0, "sawtooth", 101e6, 0.0))
    sp = WS.signal_spectrum(w, 4.0 * 4.0e8, representation="baseband", n_samples=4096, window="hann")
    ks.set_value("fig:b2:cursor", 500)
    row = ks.eval_json("[(r.index, r.value, r.x) for r in V2.readout_rows()]")[0]
    j = row[0]
    assert row[2] == pytest.approx(sp.freq_rel_hz[j], rel=1e-12) and row[1] == pytest.approx(20.0 * np.log10(sp.amplitude_spectrum_v[j]), rel=1e-9, abs=1e-9)
    # an upstream change makes the displayed spectrum OBSOLETE: stale badge, watermark, no current result, flagged readout
    ks.set_value("ctl:generator.bandwidth_hz", 450.0)
    assert badge(ks, "B2").startswith("STALE") and ks.eval_json("V2.overlay") == "STALE" and ks.eval_json("CTRL.result('B2') is None")
    assert "STALE" in ks.text("fig:b2:flag") and "STALE" in ks.text("fig:b2:readout") and ks.image("fig:b2:image")["sha256"] != sha_b2
    ks.wait_idle()
    assert badge(ks, "B2").startswith("STALE") and ks.eval_json("CALLS['B2']") == 1  # still not recomputed automatically
    ks.click("bar-B2-run")
    assert badge(ks, "B2").startswith("CURRENT") and ks.eval_json("CALLS['B2']") == 2


# ---------------------------------------------------------------------------------------------------------------- refusals
def test_refused_combination_is_flagged_not_run_and_the_plot_says_so(demo):
    ks = demo
    ks.set_value("ctl:generator.kind", "cw")                                       # the demo block draws chirps only: a REFUSED at run, with the named parameter
    ks.wait_idle()
    assert "generator.kind" in badge(ks, "B1") and badge(ks, "B1").startswith("REFUSED")
    assert ks.eval_json("V1.overlay") == "REFUSED" and "REFUSED" in ks.text("lab-message")
    assert ks.eval_json("CTRL.result('B1') is None")
    ks.set_value("ctl:generator.kind", "triangle")
    ks.wait_idle()
    assert badge(ks, "B1").startswith("CURRENT") and ks.eval_json("V1.overlay") is None
    t, f = f_inst_oracle(505e6, kind="triangle")
    assert t[-1] > 0.07                                                           # two triangle periods = 4 ramps of 20 ms
    ks.set_value("ctl:generator.kind", "sawtooth")
    ks.wait_idle()


def test_inactive_controls_are_disabled_with_the_reason_and_the_enabled_ones_stay_usable(demo):
    ks = demo
    assert ks.get("ctl:generator.bandwidth_hz", "disabled") is False
    ks.set_value("ctl:generator.kind", "cw")
    assert ks.get("ctl:generator.bandwidth_hz", "disabled") is True and ks.get("ctl:generator.chirp_s", "disabled") is True
    assert "inactive" in ks.eval_json("CTRL.rows['generator.bandwidth_hz'].reason")
    assert "INFO" in ks.eval_json("CTRL.rows['generator.bandwidth_hz'].chip.value") and "inactive" in ks.eval_json("CTRL.rows['generator.bandwidth_hz'].chip.value")
    ks.set_value("ctl:generator.kind", "sawtooth")
    assert ks.get("ctl:generator.bandwidth_hz", "disabled") is False


def test_unsupported_combination_blocks_the_blocks_after_it_and_their_run_buttons(demo):
    ks = demo
    ks.run("c3 = CTRL.make_control('propagation.clutter'); c3.widget.value = 'requested'")
    assert ks.eval_json("L.validate(STORE.state).status_of('B3')") == "REFUSED"
    assert badge(ks, "B4").startswith("NOT EVALUATED") and "upstream B3" in badge(ks, "B4")
    assert ks.get("bar-B4-run", "disabled") is True and ks.eval_json("V4.overlay") == "NOT EVALUATED"
    assert "REFUSED" in ks.eval_json("c3.chip.value") and "clutter" in ks.eval_json("c3.reason")
    ks.run("c3.widget.value = 'none'")
    ks.wait_idle()
    assert badge(ks, "B4").startswith("CURRENT") and ks.get("bar-B4-run", "disabled") is False


# ---------------------------------------------------------------------------------------------------------------- zoom / pan / cursor
def test_zoom_changes_the_image_bytes_and_reset_restores_them(demo):
    ks = demo
    full = ks.image("fig:b1:image", save_to=SHOTS / "kernel_b1_full.png")
    w0 = ks.text("fig:b1:window")
    ks.click("fig:b1:zoom-in")
    z = ks.image("fig:b1:image", save_to=SHOTS / "kernel_b1_zoom.png")
    assert z["sha256"] != full["sha256"] and ks.text("fig:b1:window") != w0
    assert ks.get("fig:b1:xrange") == [250, 750]
    t, f = f_inst_oracle(505e6)
    lo, hi = ks.eval_json("V1.xlim()")
    assert lo == pytest.approx(0.25 * float(t[-1])) and hi == pytest.approx(0.75 * float(t[-1]))
    ks.click("fig:b1:pan-right")
    assert ks.eval_json("V1.xlim()")[0] > lo
    ks.click("fig:b1:reset")
    assert ks.image("fig:b1:image")["sha256"] == full["sha256"] and ks.eval_json("V1.xlim()") == [0.0, float(t[-1])]
    ks.set_value("fig:b1:xrange", [100, 300])                                      # the range slider widget
    assert ks.eval_json("V1.xlim()") == [pytest.approx(0.1 * float(t[-1])), pytest.approx(0.3 * float(t[-1]))]
    assert ks.image("fig:b1:image")["sha256"] not in (full["sha256"], z["sha256"])


def test_cursor_readout_equals_the_plotted_data_at_the_nearest_sample(demo):
    ks = demo
    ks.run("U.TargetTable.add(targets)")                                             # a second (static) target: two traces at the cursor
    ks.wait_idle()
    t = np.linspace(0.0, 10.0, 2001)
    rows = ks.eval_json("[(r.label, r.index, r.value, r.x) for r in V4.readout_rows()]")
    assert [r[0] for r in rows] == ["R(t) t1", "R(t) t2"]
    ks.set_value("fig:b4:cursor", 333)
    cx = 0.333 * 10.0
    j = int(np.argmin(np.abs(t - cx)))
    rows = ks.eval_json("[(r.label, r.index, r.value, r.x) for r in V4.readout_rows()]")
    assert all(r[1] == j and r[3] == pytest.approx(t[j]) for r in rows)
    # t1: R(t) = 1.5 + 3 mm sin(2 pi 0.2 t + 0.8) (the reference scene), t2: static at 2.0 m  (closed forms, independent of the engine trajectory classes)
    assert rows[0][2] == pytest.approx(1.5 + 3.0e-3 * np.sin(2 * np.pi * 0.2 * t[j] + 0.8), abs=1e-12)
    assert rows[1][2] == pytest.approx(2.0, abs=1e-12)
    txt = ks.text("fig:b4:readout")
    m1 = re.search(r"R\(t\) t1.*?\(sample \d+\)\s+([0-9.]+) m", txt)
    want = 1.5 + 3.0e-3 * np.sin(2 * np.pi * 0.2 * t[j] + 0.8)
    assert m1 and abs(float(m1.group(1)) - want) <= 5.0e-4 * want and re.search(r"R\(t\) t2.*?\(sample \d+\)\s+2 m", txt)
    ks.run("V4.set_visible('R(t) t2', False)")
    assert [r[0] for r in ks.eval_json("[(r.label,) for r in V4.readout_rows()]")] == ["R(t) t1"]


# ---------------------------------------------------------------------------------------------------------------- target table, mode, reset, text
def test_target_table_buttons_and_motion_dropdown_in_the_kernel(demo):
    ks = demo
    ks.click("targets-add")
    assert ks.eval_json("[t.id for t in STORE.state.targets.targets]") == ["t1", "t2"] and "target-row:t2" in ks.tags()
    ks.wait_idle()
    assert ks.eval_json("len(V4.spec.panels[0].lines)") == 2                       # B4 recomputed with both targets
    ks.set_value("ctl:targets[t1].motion", "constant_velocity")
    assert ks.eval_json("STORE.state.targets.by_id('t1').motion") == "constant_velocity"
    assert ks.eval_json("targets.row('t1')['fields']['velocity_mps'].box.layout.display") == ""
    assert ks.eval_json("targets.row('t1')['fields']['osc_frequency_hz'].box.layout.display") == "none"
    ks.set_value("ctl:targets[t1].velocity_mps", 0.25)
    assert ks.eval_json("STORE.state.targets.by_id('t1').velocity_mps") == 0.25
    ks.click("target-remove:t2")
    assert ks.eval_json("[t.id for t in STORE.state.targets.targets]") == ["t1"]
    ks.click("targets-reference")
    assert ks.eval_json("STORE.state.targets == L.default_state('lab_class_example').targets")
    assert ks.eval_json("STORE.state.targets.by_id('t1').osc_frequency_hz") == 0.2
    ks.set_value("ctl:targets[t1].enabled", False)                                 # the scene is empty: B4 is REFUSED (L-NO-TARGET), with the project vocabulary
    assert badge(ks, "B4").startswith("REFUSED") and ks.eval_json("L.validate(STORE.state).status_of('B4')") == "REFUSED"
    ks.set_value("ctl:targets[t1].enabled", True)


def test_mode_toggle_and_isolated_semantics_in_the_kernel(demo):
    ks = demo
    ks.click("bar-B2-run")
    assert badge(ks, "B2").startswith("CURRENT")
    ks.set_value("ctl:mode", "isolated")
    assert ks.eval_json("STORE.state.mode") == "isolated"
    assert badge(ks, "B2").startswith("STALE")                                       # the mode is part of every hash
    ks.wait_idle()
    ks.click("bar-B2-run")
    assert badge(ks, "B2").startswith("CURRENT")
    ks.set_value("ctl:generator.bandwidth_hz", 420.0)
    ks.wait_idle()
    # isolated: B2 is studied on the canonical upstream; the user's B1 change does not make it obsolete (lab_core's hash logic, checked against a direct hash comparison here)
    a = L.default_state("lab_class_example").with_mode("isolated")
    b = L.set_field(a, "generator.bandwidth_hz", 4.2e8)
    assert L.block_hash(a, "B2") == L.block_hash(b, "B2") and L.block_hash(a, "B1") != L.block_hash(b, "B1")
    assert badge(ks, "B2").startswith("CURRENT") and badge(ks, "B1").startswith("CURRENT")
    assert ks.eval_json("CTRL.cache.status('B2', STORE.state)") == "current"


def test_reset_button_restores_the_default_scene_and_syncs_the_widgets(demo):
    ks = demo
    ks.set_value("ctl:generator.bandwidth_hz", 250.0)
    ks.set_value("ctl:generator.chirp_s", 30.0)
    assert ks.eval_json("STORE.state.generator.chirp_s") == pytest.approx(0.03)
    ks.click("reset-button")
    d = L.default_state("lab_class_example")
    assert ks.eval_json("STORE.state.generator.bandwidth_hz") == d.generator.bandwidth_hz and ks.eval_json("STORE.state.generator == L.default_state('lab_class_example').generator")
    assert ks.get("ctl:generator.bandwidth_hz") == 505.0 and ks.get("ctl:generator.chirp_s") == 20.0
    ks.wait_idle()
    assert badge(ks, "B1").startswith("CURRENT")


def test_out_of_range_value_in_the_kernel_is_refused_and_the_state_is_untouched(demo):
    ks = demo
    ks.set_value("ctl:generator.chirp_s", -5.0)
    assert ks.eval_json("STORE.state.generator.chirp_s") == pytest.approx(0.02)
    assert "REFUSED" in ks.eval_json("CTRL.rows['generator.chirp_s'].chip.value") and "chirp_s" in ks.eval_json("CTRL.rows['generator.chirp_s'].error")
    assert "REFUSED" in ks.text("lab-message")
    assert ks.eval_json("CTRL.debouncer.idle")


def test_pedagogical_panels_render_in_the_kernel(demo):
    ks = demo
    assert ks.eval_json("ROOT.children[0].children[1].selected_index") is None and ks.eval_json("EXPL.selected_index") is None
    assert "Demo scope" in ks.text("scope:demo:top") and "Chirp slope" in ks.eval_json("HEADER.children[1].children[0].value")
    assert "1. Scientific question" in ks.eval_json("EXPL.children[0].value") and "7. Valid and unsupported conclusions" in ks.eval_json("EXPL.children[0].value")
    keys = ks.eval_json("[e.key for e in U.TRACE_REGISTRY.entries()]")
    assert "b1/f_inst" in keys and "b4/R(t) t1" in keys


# ---------------------------------------------------------------------------------------------------------------- lifecycle
def test_the_kernel_process_is_gone_after_shutdown():
    psutil = pytest.importorskip("psutil")
    with KH.KernelSession() as s:
        pid = s.pid
        assert pid and psutil.pid_exists(pid)
        assert s.eval_json("1 + 1") == 2
    import time
    time.sleep(0.5)
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE



# ---------------------------------------------------------------------------------------------------------------- A0b fix pass: failing render, repaint cost, harness gaps
def test_a_failing_render_in_the_real_kernel_is_an_error_with_a_watermark_not_a_stuck_running_badge(demo):
    """ui-A0b-F01 in a real kernel with the real asyncio debouncer: the render callback of B1 raises while the debounced update runs."""
    ks = demo
    ks.run("BOOM = {'on': True}\ndef _bad(res, st):\n    if BOOM['on']:\n        raise ValueError('boom in render B1')\nCTRL.register_block('B1', compute_b1, _bad)")
    sha_ok = ks.image("fig:b1:image")["sha256"]
    ks.set_value("ctl:generator.bandwidth_hz", 300.0)
    ks.wait_idle()
    b = badge(ks, "B1")
    assert b.startswith("ERROR") and "boom in render B1" in b and "RUNNING" not in b, b
    assert ks.eval_json("V1.overlay") == "ERROR" and "ERROR" in ks.text("fig:b1:flag") and "ERROR" in ks.text("fig:b1:readout")
    assert ks.image("fig:b1:image")["sha256"] != sha_ok                              # the old picture carries the ERROR watermark
    assert "ERROR" in ks.text("lab-message") and "boom in render B1" in ks.text("lab-message")
    assert ks.eval_json("[str(e) for e in CTRL.debouncer.errors]") == [] and ks.eval_json("CTRL.running == set()")
    assert "boom in render B1" in ks.eval_json("CTRL.errors['B1']")
    ks.run("BOOM['on'] = False")
    ks.set_value("ctl:generator.bandwidth_hz", 310.0)
    ks.wait_idle()
    assert badge(ks, "B1").startswith("CURRENT") and ks.eval_json("V1.overlay") is None and ks.text("fig:b1:flag") == ""     # recovered; the fixture checks CTRL.errors == {}


def test_returning_in_the_real_kernel_to_a_configuration_whose_render_failed_is_never_current_with_another_figure(demo):
    """ui-A0b-R1-F01b in a real kernel: render fails for 370 MHz, a good 380 MHz follows, then BACK to 370 MHz (a cache hit whose drawing failed). The badge must be ERROR and
    the picture of 380 MHz must carry the ERROR watermark, never CURRENT with the 380 MHz picture; a refusal named by the render follows the same rule."""
    ks = demo
    ks.run("BOOM = {'mode': 'error'}\n"
           "def _bad(res, st):\n"
           "    if abs(st.generator.bandwidth_hz - 3.7e8) < 1:\n"
           "        if BOOM['mode'] == 'error':\n"
           "            raise ValueError('boom at 370 MHz')\n"
           "        raise L.LabRefusal('generator.bandwidth_hz', 'render refuses 370 MHz')\n"
           "CTRL.register_block('B1', compute_b1, _bad)")
    ks.set_value("ctl:generator.bandwidth_hz", 370.0)
    ks.wait_idle()
    assert badge(ks, "B1").startswith("ERROR") and ks.eval_json("V1.overlay") == "ERROR"
    ks.set_value("ctl:generator.bandwidth_hz", 380.0)
    ks.wait_idle()
    assert badge(ks, "B1").startswith("CURRENT") and ks.eval_json("V1.overlay") is None
    sha_380 = ks.image("fig:b1:image")["sha256"]
    ks.set_value("ctl:generator.bandwidth_hz", 370.0)
    ks.wait_idle()
    b = badge(ks, "B1")
    assert ks.eval_json("STORE.state.generator.bandwidth_hz") == pytest.approx(3.7e8)
    assert b.startswith("ERROR") and "boom at 370 MHz" in b and not b.startswith("CURRENT"), b
    assert ks.eval_json("V1.overlay") == "ERROR" and "ERROR" in ks.text("fig:b1:flag")
    assert ks.image("fig:b1:image")["sha256"] != sha_380                              # the 380 MHz picture, now watermarked: not shown as the 370 MHz result
    assert ks.eval_json("CTRL.cache.status('B1', STORE.state)") == "current"          # the cache holds the 370 MHz result; the DRAWING is what failed
    ks.run("BOOM['mode'] = 'refuse'")
    ks.set_value("ctl:generator.bandwidth_hz", 380.0)
    ks.wait_idle()
    ks.set_value("ctl:generator.bandwidth_hz", 370.0)
    ks.wait_idle()
    b = badge(ks, "B1")
    assert b.startswith("REFUSED") and "generator.bandwidth_hz" in b and ks.eval_json("V1.overlay") == "REFUSED"
    ks.run("BOOM['mode'] = 'none'")
    ks.set_value("ctl:generator.bandwidth_hz", 310.0)
    ks.wait_idle()
    assert badge(ks, "B1").startswith("CURRENT") and ks.eval_json("V1.overlay") is None and ks.text("fig:b1:flag") == ""     # the fixture checks CTRL.errors == {}


def test_an_edit_in_the_real_kernel_costs_two_png_renders_per_active_figure_and_none_for_inactive_ones(demo):
    ks = demo
    ks.wait_idle()
    ks.run("R0 = (V1.renders, V2.renders, V4.renders)")
    ks.set_value("ctl:generator.bandwidth_hz", 300.0)
    assert ks.eval_json("(V1.renders - R0[0], V2.renders - R0[1], V4.renders - R0[2])") == [1, 0, 1]          # B2 never computed: its placeholder watermark is already NOT COMPUTED
    ks.wait_idle()
    assert ks.eval_json("(V1.renders - R0[0], V2.renders - R0[1], V4.renders - R0[2])") == [2, 0, 2]
    ks.run("CTRL.set_active_blocks({'B1'}); R1 = (V1.renders, V2.renders, V4.renders)")
    ks.set_value("ctl:generator.bandwidth_hz", 310.0)
    ks.wait_idle()
    assert ks.eval_json("(V1.renders - R1[0], V2.renders - R1[1], V4.renders - R1[2])") == [2, 0, 0]
    assert ks.eval_json("V4._dirty") is True and ks.eval_json("V4.overlay") is None and "render pending" in ks.text("fig:b4:flag")          # new data in the model, picture pending
    ks.run("CTRL.set_active_blocks(None)")
    assert ks.eval_json("V4._dirty") is False and ks.eval_json("V4.renders - R1[2]") == 1


def test_harness_sends_nan_inf_and_numpy_values_and_reads_numpy_back(ks):
    """ui-A0b-F10: the repr of nan / inf is not Python code (NameError), numpy integers came back as the string '5'."""
    s = ks
    s.run(KH.DEMO_SETUP.replace("@REPO@", str(KH.REPO)))
    s.run(KH.DEMO_BUILD, timeout=180)
    chirp = s.eval_json("STORE.state.generator.chirp_s")
    for bad in (float("nan"), float("inf"), float("-inf"), np.float64("nan")):
        s.set_value("ctl:generator.chirp_s", bad)                                      # reaches the widget: the refusal is the CONTROLLER's, named
        assert s.eval_json("STORE.state.generator.chirp_s") == chirp
        assert "chirp_s" in s.eval_json("CTRL.rows['generator.chirp_s'].error"), bad
    s.set_value("ctl:generator.chirp_s", np.float64(25.0))
    assert s.eval_json("STORE.state.generator.chirp_s") == pytest.approx(0.025)
    s.set_value("fig:b1:xrange", (np.int64(100), np.int64(300)))
    assert s.eval_json("V1.xlim()[0] > 0") is True
    assert s.eval_json("np.int64(5)") == 5 and isinstance(s.eval_json("np.int64(5)"), int)
    assert s.eval_json("np.float32(1.5)") == 1.5 and s.eval_json("np.bool_(True)") is True and s.eval_json("np.array([[1, 2], [3, 4]])") == [[1, 2], [3, 4]]
    assert s.eval_json("{3, 1, 2}") == [1, 2, 3] and s.eval_json("np.arange(3, dtype=np.int32).sum()") == 3 and s.eval_json("complex(1, -2)") == [1.0, -2.0]
    nan = s.eval_json("float('nan')")
    assert nan != nan
    s.set_value("ctl:generator.chirp_s", 20.0)


def test_harness_can_behave_like_a_frontend_user_disabled_widgets_and_slider_rails(ks):
    s = ks
    s.run(KH.DEMO_SETUP.replace("@REPO@", str(KH.REPO)))
    s.run(KH.DEMO_BUILD, timeout=180)
    assert s.get("ctl:generator.bandwidth_hz", "max") == 900.0
    with pytest.raises(AssertionError) as e:
        s.set_value("ctl:generator.bandwidth_hz", 5000.0, respect_disabled=True)
    assert "outside the rail" in str(e.value) and s.eval_json("STORE.state.generator.bandwidth_hz") == 505e6
    s.set_value("ctl:generator.bandwidth_hz", 5000.0)                                  # the default kernel-side assignment CLAMPS silently: documented gap of a non-frontend setter
    assert s.eval_json("STORE.state.generator.bandwidth_hz") == 900e6
    s.set_value("ctl:generator.bandwidth_hz", 450.0, respect_disabled=True)
    assert s.eval_json("STORE.state.generator.bandwidth_hz") == 450e6
    s.set_value("ctl:generator.kind", "cw")
    assert s.get("ctl:generator.bandwidth_hz", "disabled") is True
    with pytest.raises(AssertionError) as e:
        s.set_value("ctl:generator.bandwidth_hz", 400.0, respect_disabled=True)
    assert "is disabled" in str(e.value) and s.eval_json("STORE.state.generator.bandwidth_hz") == 450e6
    s.set_value("ctl:generator.kind", "sawtooth", respect_disabled=True)
    s.wait_idle()
    s.run("CTRL.bars['B1'].run_button.disabled = True")
    with pytest.raises(AssertionError) as e:
        s.click("bar-B1-run", respect_disabled=True)
    assert "disabled" in str(e.value)
    s.run("CTRL.bars['B1'].run_button.disabled = False")
    s.click("bar-B1-run", respect_disabled=True)


def test_wait_idle_without_a_controller_is_an_error_not_a_silent_return():
    """ui-A0b-F10: wait_idle returned at once when the kernel had no CTRL (a typo in the app's global name hid every race)."""
    with KH.KernelSession() as s:
        with pytest.raises(AssertionError) as e:
            s.wait_idle(timeout=5)
        assert "no controller named CTRL" in str(e.value)
        s.run("class _C:\n    def idle(self):\n        return True\nCTRL = _C()")
        assert s.wait_idle(timeout=5) >= 0.0


def test_py_literal_is_valid_python_for_every_value_the_tests_send():
    import math
    cases = [1, -2, 0.1, 1e-300, True, None, "a'b\"c", (1, 2), (1,), [1, [2.5, "x"]], {"a": (1, 2)}, np.int64(7), np.float64(2.5), np.bool_(True), np.array([1.0, 2.0])]
    for v in cases:
        got = eval(KH.py_literal(v))
        want = v.tolist() if hasattr(v, "tolist") else v
        assert got == want and type(got) is type(want), (v, KH.py_literal(v))
    for bad in (float("nan"), float("inf"), float("-inf")):
        got = eval(KH.py_literal(bad))
        assert (math.isnan(got) if bad != bad else got == bad)
    nested = eval(KH.py_literal([float("nan"), (float("inf"), 1)]))
    assert math.isnan(nested[0]) and nested[1] == (math.inf, 1)


def test_scope_tabs_in_the_real_kernel_tie_the_tab_to_the_painted_figures(demo):
    """ui-A0b-F02 residual (round 3): the shell built with CTRL.scope_tabs makes the selected tab decide what an edit paints, through the real Tab model of a real kernel."""
    ks = demo
    ks.wait_idle()
    ks.run("import ipywidgets as _W; TABS = CTRL.scope_tabs([('s1', _W.HTML('a'), ('B1',)), ('s2', _W.HTML('b'), ('B2', 'B4'))]); R1 = (V1.renders, V2.renders, V4.renders)")
    assert ks.eval_json("[TABS.selected_index, TABS.get_title(0), TABS.get_title(1)]") == [0, "s1", "s2"]
    assert ks.eval_json("[V1.active, V2.active, V4.active]") == [True, False, False]
    ks.set_value("ctl:generator.bandwidth_hz", 320.0)
    ks.wait_idle()
    assert ks.eval_json("(V1.renders - R1[0], V2.renders - R1[1], V4.renders - R1[2])") == [2, 0, 0]
    ks.run("TABS.selected_index = 1")
    assert ks.eval_json("[V1.active, V2.active, V4.active]") == [False, True, True]
    assert ks.eval_json("V4.renders - R1[2]") == 1 and ks.eval_json("V4._dirty") is False
    ks.run("CTRL.set_active_blocks(None)")
