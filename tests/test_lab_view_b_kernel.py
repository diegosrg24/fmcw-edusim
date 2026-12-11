"""A1b_view - the scope 4-6 panels driven through a REAL Jupyter kernel (jupyter_client, tests/lab_kernel_harness.py): the widgets live in the kernel; the tests set .value, call
Button.click() and read the labels / Image bytes / state back, and assert on SCIENTIFIC content (the displayed number against a closed form or a direct fmcwsim call in THIS process), never
only 'the cell ran'. Kernel side only: the rendered frontend is tests/test_lab_view_b_browser.py. Real Colab / ipywidgets 7.7.1: NOT testable here (PENDING). SYNTHETIC.

Oracles: closed forms (R(t) of the oscillation, the linear LNA gain 10^(G/20)), `fmcwsim.iq.image_ratio` and `lab_ui.eng_format` called in this process, lab_core hashes. Tolerances: copies of
numbers are EXACT; the 15-digit clean display of a widget is the only rounding; closed forms 1e-9 relative (stated at each use)."""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402
from fmcwsim import iq as IQ  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

SHOTS = HERE.parent / "build_lab" / "A1b_view" / "screens"

SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
import numpy as np
import ipywidgets as W
from fmcwsim import lab_core as L, lab_chain as C, lab_ui as U, lab_view_b as V, lab_compute_b as CB, lab_text_b as TB
ENV = U.guard_setup()
'''

BUILD = r'''
STORE = L.LabStore(L.default_state("@SCALE@"))
CTRL = U.LabController(STORE, debounce_s=0.25, registry=U.TraceRegistry())
RUNNER = C.ChainRunner()
PANELS = V.make_panels(CTRL, RUNNER, include_mode=False)
MODE = CTRL.make_control("mode")
CLUTTER = CTRL.make_control("propagation.clutter")
TAB = V.scopes_tab(PANELS)
ROOT = W.VBox([MODE.box, CLUTTER.box, CTRL.reset_button(), CTRL.message, TAB])
CTRL.start()
def _state(path):
    return L.get_field(STORE.state, path)
'''


@pytest.fixture(scope="module")
def ks():
    s = KH.KernelSession()
    s.start()
    s.run(SETUP.replace("@REPO@", str(HERE.parent)))
    yield s
    s.shutdown()


def build(ks, scale="scaled_educational"):
    ks.run(BUILD.replace("@SCALE@", scale), timeout=240)
    return ks


@pytest.fixture
def demo(ks):
    build(ks)
    yield ks
    assert ks.eval_json("[str(e) for e in CTRL.debouncer.errors]") == []              # no swallowed exception in any debounced update
    assert ks.eval_json("CTRL.errors") == {}
    assert ks.eval_json("[p.errors for p in PANELS.values()]") == [[], [], []]


def badge(ks, b):
    return ks.text(f"bar-{b}-badge")


def sel(ks, block, pid):
    ks.run(f"PANELS[{block!r}].select_plot({pid!r})")


def readout_rows(ks, block, pid, k=0):
    return ks.eval_json(f"[(r.label, r.index, r.x, r.value, r.y_unit) for r in PANELS[{block!r}].plots[{pid!r}].views[{k}].readout_rows()]")


# ============================================================================================================ the harness sees real widgets
def test_the_panels_are_real_widgets_of_this_venvs_kernel(demo):
    ks = demo
    assert ks.eval_json("sys.executable").lower().endswith(r".venv\scripts\python.exe") and ks.eval_json("ENV.usable")
    assert ks.eval_json("[type(w).__name__ for w in (TAB, PANELS['B4'].tabs, CTRL.widget_by_tag('ctl:targets[t1].range_m'), CTRL.widget_by_tag('ctl:mixer.architecture'), "
                        "CTRL.widget_by_tag('bar-B4-run'), CTRL.widget_by_tag('targets-add'))]") == ["Tab", "Tab", "FloatSlider", "Dropdown", "Button", "Button"]
    tags = set(ks.tags())
    for t in ("view:scopes-4-6", "view:B4", "view:B5", "view:B6", "view:B4:tabs", "view:B4:derived", "view:B4:validity", "view:B6:physical", "ctl:targets[t1].range_m", "ctl:rx.lna_gain_db",
              "ctl:mixer.iq_gain_error", "ctl:mixer.noise_seed", "opt:s5.echoes_sum:mode", "opt:s6.rf_lo:signal_view", "targets-add", "targets-reference", "targets-ref-select", "bar-B5-run",
              "plot-text:s4.geometry", "plot-text:s6.iq_plane", "scope:scope4_targets", "scope:scope6_mixer_iq", "view:s4.signals:question", "fig:s4.geometry:image", "fig:s5.echoes_sum:image"):
        assert t in tags, t
    assert ks.eval_json("[p.block for p in PANELS.values()]") == ["B4", "B5", "B6"]
    assert badge(ks, "B4").startswith("CURRENT") and badge(ks, "B5").startswith("CURRENT") and badge(ks, "B6").startswith("CURRENT")


# ============================================================================================================ scope 4
def test_scope4_a_range_edit_flows_from_the_slider_to_the_state_the_stale_marks_and_the_figures(demo):
    ks = demo
    sel(ks, "B4", "s4.position")
    ks.set_value("fig:s4.position:cursor", 400)
    sha0 = ks.image("fig:s4.position:image")["sha256"]
    r0 = ks.eval_json("_state('targets[t1].range_m')")
    ks.set_value("ctl:targets[t1].range_m", 1.2)
    assert ks.eval_json("_state('targets[t1].range_m')") == 1.2 and r0 != 1.2                       # widget (m) -> LabState (SI m)
    assert badge(ks, "B4").startswith("STALE") and badge(ks, "B5").startswith("STALE") and badge(ks, "B6").startswith("STALE")
    assert ks.eval_json("PANELS['B4'].plots['s4.position'].views[0].overlay") == "STALE" and "STALE" in ks.text("fig:s4.position:flag")
    assert "STALE" in ks.text("view:s4.position:status") and "blocks made obsolete (integrated)" in ks.text("view:B4:change") and "B3, B4, B5" in ks.text("view:B4:change")
    ks.wait_idle()
    assert badge(ks, "B4").startswith("CURRENT") and ks.eval_json("PANELS['B4'].plots['s4.position'].views[0].overlay") is None
    assert ks.image("fig:s4.position:image")["sha256"] != sha0
    # the displayed R(t) is the closed form of the oscillation about the NEW mean range: R_mean + x_r sin(2 pi f_m t + phi_m) at the sample's own time
    rows = readout_rows(ks, "B4", "s4.position")
    name, idx, x, val, unit = rows[0]
    am, fm, ph = (ks.eval_json(f"_state('targets[t1].{k}')") for k in ("osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad"))
    want = 1.2 + am * np.sin(2 * np.pi * fm * x + ph)
    assert unit == "m" and abs(val - want) <= 1e-9 * 1.2                                                # the ground truth R(t) is evaluated directly (no retarded-time term)
    txt = ks.text("fig:s4.position:readout")
    assert f"sample {idx}" in txt and U.eng_format(val, "m").split()[0][:4] in txt
    # the derived table says the peak speed of the oscillation (2 pi f_m x_r), the mechanical frequency is a different row from the Doppler
    tbl = ks.text("view:B4:derived")
    assert U.eng_format(2 * np.pi * fm * am, "m/s") in tbl and "t1.mechanical_frequency_hz" in tbl and "t1.peak_doppler_first_order_hz" in tbl


def test_scope4_zoom_pan_cursor_and_reset_of_a_figure(demo):
    ks = demo
    sel(ks, "B4", "s4.signals")
    ks.click("fig:s4.signals:reset")
    sha_full = ks.image("fig:s4.signals:image")["sha256"]
    ks.set_value("fig:s4.signals:cursor", 800)
    t800 = ks.text("fig:s4.signals:readout")
    ks.set_value("fig:s4.signals:cursor", 200)
    assert ks.text("fig:s4.signals:readout") != t800
    ks.click("fig:s4.signals:zoom-in")
    w1 = ks.text("fig:s4.signals:window")
    assert ks.image("fig:s4.signals:image")["sha256"] != sha_full
    ks.click("fig:s4.signals:pan-right")
    assert ks.text("fig:s4.signals:window") != w1
    ks.click("fig:s4.signals:reset")
    ks.set_value("fig:s4.signals:cursor", 200)
    assert ks.text("fig:s4.signals:window") != w1
    assert ks.eval_json("PANELS['B4'].plots['s4.signals'].views[0].xlim() == PANELS['B4'].plots['s4.signals'].views[0].full_extent()")
    # every visible trace is in the readout with its units, nearest sample (no interpolation)
    rows = readout_rows(ks, "B4", "s4.signals")
    names = ks.eval_json("PANELS['B4'].plots['s4.signals'].pd.trace_names()")
    assert [r[0] for r in rows] == list(names) and all(r[4] for r in rows)


def test_scope4_targets_are_added_edited_enabled_and_removed_through_the_widgets(demo):
    ks = demo
    ks.click("targets-add")
    assert ks.eval_json("[t.id for t in STORE.state.targets.targets]") == ["t1", "t2"] and "target t2 added" in ks.text("targets-message")
    assert "t2 (target 2): static at" in ks.text("targets-summary")
    ks.set_value("ctl:targets[t2].range_m", 2.4)
    assert ks.eval_json("_state('targets[t2].range_m')") == 2.4 and ks.eval_json("_state('targets[t1].range_m')") == 0.9      # independent edit
    ks.set_value("ctl:targets[t2].motion", "constant_velocity")
    assert ks.get("ctl:targets[t2].velocity_mps", "disabled") is False
    assert ks.eval_json("CTRL.rows['targets[t2].velocity_mps'].box.layout.display") == "" and ks.eval_json("CTRL.rows['targets[t1].velocity_mps'].box.layout.display") == "none"
    ks.set_value("ctl:targets[t2].velocity_mps", 0.1)
    assert ks.eval_json("_state('targets[t2].velocity_mps')") == 0.1
    ks.wait_idle()
    # two enabled targets: two echoes in the signals plot of scope 4 and two rows of the separate view of scope 5 (plus the coherent sum)
    sel(ks, "B4", "s4.signals")
    assert sum(1 for n in ks.eval_json("PANELS['B4'].plots['s4.signals'].pd.trace_names()") if n.startswith("echo ")) == 2
    sel(ks, "B5", "s5.echoes_sum")
    assert sum(1 for n in ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].pd.trace_names()") if n.startswith("echo ")) == 2
    # disable t1: its echo leaves every later scope, the physical target t2 is untouched
    ks.set_value("ctl:targets[t1].enabled", False)
    ks.wait_idle()
    assert sum(1 for n in ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].pd.trace_names()") if n.startswith("echo ")) == 1
    sel(ks, "B4", "s4.geometry")
    assert any(n.endswith("(disabled)") for n in ks.eval_json("PANELS['B4'].plots['s4.geometry'].pd.trace_names()"))
    ks.click("target-remove:t2")                                                                       # t2 is now the last ENABLED target: refused by name, nothing changes
    assert ks.eval_json("[t.id for t in STORE.state.targets.targets]") == ["t1", "t2"] and "REFUSED" in ks.text("targets-message") and "ENABLED" in ks.text("targets-message")
    ks.set_value("ctl:targets[t1].enabled", True)
    ks.click("target-remove:t2")
    assert ks.eval_json("[t.id for t in STORE.state.targets.targets]") == ["t1"] and "t2" not in " ".join(t for t in ks.tags() if t.startswith("ctl:targets"))
    ks.wait_idle()
    assert badge(ks, "B4").startswith("CURRENT")


def test_scope4_the_reference_scene_loads_only_the_targets(demo):
    ks = demo
    names = ks.eval_json("[o[1] for o in PANELS['B4'].targets.ref_select.options]")
    multi = next(n for n in names if n and "_multi_" in n)
    ks.set_value("targets-ref-select", multi)
    ks.click("targets-ref-load")
    assert ks.eval_json("[(t.id, t.motion) for t in STORE.state.targets.targets]") == [["t1", "oscillating"], ["t2", "static"], ["t3", "constant_velocity"]]
    assert "3 target(s)" in ks.text("targets-message")
    ks.click("targets-reference")                                                                     # '0.2 Hz reference': the default scene of the scale
    assert ks.eval_json("[t.id for t in STORE.state.targets.targets]") == ["t1"] and "reference scene" in ks.text("targets-message")


def test_scope4_a_disabled_last_target_is_refused_by_name_and_the_figures_say_so(demo):
    ks = demo
    sel(ks, "B4", "s4.signals")
    ks.set_value("ctl:targets[t1].enabled", False)
    assert badge(ks, "B4").startswith("REFUSED") and badge(ks, "B5").startswith("NOT EVALUATED") and ks.get("bar-B4-run", "disabled") is True
    txt = ks.text("view:s4.signals:reasons")
    assert "targets" in txt and "L-NO-TARGET" in txt and "REFUSED" in ks.text("view:s4.signals:status")
    assert ks.eval_json("PANELS['B4'].plots['s4.signals'].views[0].widget.layout.display") == "none"
    ks.wait_idle()
    assert ks.eval_json("[e.source for e in CTRL.registry.entries() if e.block == 'B4']") == []         # nothing obsolete reaches the oscilloscope (the geometry too: REFUSED, no target)
    assert ks.eval_json("PANELS['B4'].plots['s4.geometry'].pd.status") == "REFUSED"
    ks.set_value("ctl:targets[t1].enabled", True)
    ks.wait_idle()
    assert badge(ks, "B4").startswith("CURRENT") and ks.eval_json("PANELS['B4'].plots['s4.signals'].views[0].widget.layout.display") == ""


def test_scope4_geometry_follows_the_edit_before_any_block_is_recomputed(demo):
    ks = demo
    sel(ks, "B4", "s4.geometry")
    n0 = ks.eval_json("CTRL.count('compute', 'B4')")
    ks.set_value("ctl:targets[t1].azimuth_deg", 30.0)
    assert badge(ks, "B4").startswith("CURRENT") and ks.eval_json("CTRL.count('compute', 'B4')") == n0   # no antenna pattern: the angle never reaches the engine (lab_core hashes it only when a pattern is in use) ...
    ks.set_value("ctl:targets[t1].range_m", 1.1)
    ks.run("CTRL.debouncer.cancel('auto')")                                                            # block updates are held back: only the live geometry reacts
    ks.wait_idle()
    assert ks.eval_json("CTRL.count('compute', 'B4')") == n0 and badge(ks, "B4").startswith("STALE")
    c = ks.eval_json("[(z.real, z.imag) for z in PANELS['B4'].plots['s4.geometry'].pd.trace('t1 (oscillating target)').y[:-1]]")
    zc = np.mean([complex(a, b) for a, b in c])
    r = ks.eval_json("_state('targets[t1].range_m')")
    assert r == 1.1 and abs(zc - r * np.exp(1j * np.radians(30.0))) <= 1e-12 * r                                      # the marker sits at R u(azimuth): 25-point circle, the last point repeats the first
    assert ks.eval_json("PANELS['B4'].plots['s4.geometry'].views[0].last_axis_labels[0].startswith('along boresight')")
    assert ks.eval_json("PANELS['B4'].plots['s4.geometry'].views[0].spec.panels[0].equal_axis")
    assert "RADIAL" in ks.text("view:s4.geometry:record")                                               # the radial model is stated in the plot record
    ks.run("CTRL.run('B4')")
    assert badge(ks, "B4").startswith("CURRENT")


# ============================================================================================================ scope 5
def test_scope5_lna_gain_scales_the_displayed_output_exactly_as_10_to_the_G_over_20(demo):
    ks = demo
    sel(ks, "B5", "s5.echoes_sum")
    ks.set_value("view:B5:tabs", 0)
    g0 = ks.eval_json("_state('rx.lna_gain_db')")
    ks.set_value("fig:s5.echoes_sum:cursor", 500)
    r0 = {r[0]: (r[1], r[3]) for r in readout_rows(ks, "B5", "s5.echoes_sum")}
    ks.set_value("ctl:rx.lna_gain_db", g0 + 10.0)
    assert badge(ks, "B5").startswith("STALE") and badge(ks, "B4").startswith("CURRENT")             # the receiver is downstream of the targets: B4 keeps its result
    ks.wait_idle()
    r1 = {r[0]: (r[1], r[3]) for r in readout_rows(ks, "B5", "s5.echoes_sum")}
    assert set(r0) == set(r1) and "coherent sum" in r1
    for k in r0:
        assert r0[k][0] == r1[k][0]                                                                     # the same sample
        assert abs(r1[k][1] / r0[k][1] - 10.0 ** (10.0 / 20.0)) <= 1e-9 * 10.0 ** 0.5                    # a linear voltage gain of the LNA stage: exactly 10^(G/20) (float64 chain)
    assert badge(ks, "B6").startswith("CURRENT") or badge(ks, "B6").startswith("STALE")
    assert "total_gain_db" in ks.text("view:B5:derived")
    tg = ks.eval_json("PANELS['B5'].derived()['total_gain_db'].value")
    assert tg > 0


def test_scope5_three_viewing_modes_never_deactivate_the_physical_target(demo):
    ks = demo
    ks.click("targets-add")
    ks.set_value("ctl:targets[t2].range_m", 1.8)
    ks.wait_idle()
    sel(ks, "B5", "s5.echoes_sum")
    h0 = ks.eval_json("L.block_hash(STORE.state, 'B5')")
    for mode, want in (("single", 1), ("separate", 2), ("coherent", 0)):
        ks.set_value("opt:s5.echoes_sum:mode", mode)
        ks.wait_idle()
        names = ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].pd.trace_names()")
        assert sum(1 for n in names if n.startswith("echo ")) == want and ("coherent sum" in names) == (True)
        assert ks.eval_json("L.block_hash(STORE.state, 'B5')") == h0 and ks.eval_json("[t.enabled for t in STORE.state.targets.targets]") == [True, True]
        assert badge(ks, "B5").startswith("CURRENT")
    ks.set_value("opt:s5.echoes_sum:quantity", "power_dbm")
    ks.wait_idle()
    assert ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].views[0].readout_rows()[0].y_unit") == "dBm"


def test_scope5_noise_realization_is_one_seeded_draw_and_unsupported_cases_are_flagged_with_the_reason(demo):
    ks = demo
    sel(ks, "B5", "s5.before_after")
    ks.set_value("opt:s5.before_after:noise", "realization")                                           # the scaled scene is a SAWTOOTH with the noise budget off
    ks.wait_idle()
    chip = ks.text("opt:s5.before_after:noise:chip")
    assert "NOT EVALUATED" in chip and "rx.noise_enabled" in chip
    assert "rx.noise_enabled" in ks.text("view:s5.before_after:reasons") and ks.eval_json("PANELS['B5'].plots['s5.before_after'].pd.status") == "NOT_EVALUATED"
    assert all(d == "none" for d in ks.eval_json("[v.widget.layout.display for v in PANELS['B5'].plots['s5.before_after'].views]"))      # no figure for a plot that cannot be evaluated
    ks.set_value("ctl:rx.noise_enabled", True)
    ks.wait_idle()
    assert "generator.kind" in ks.text("opt:s5.before_after:noise:chip")                                 # now the swept waveform is what the engine cannot draw
    ks.run("STORE.set_many({'generator.kind': 'cw', 'generator.phase_model': 'vco'})")                  # scene setup (the generator controls belong to the scope 1 panel)
    ks.wait_idle()
    assert ks.text("opt:s5.before_after:noise:chip") == "" and ks.eval_json("PANELS['B5'].plots['s5.before_after'].pd.status") == "EVALUATED"
    names = ks.eval_json("PANELS['B5'].plots['s5.before_after'].pd.trace_names()")
    assert any("realization" in n or "noisy" in n or "draw" in n for n in names), names
    shas = {}
    for seed in (1, 1, 2):
        ks.set_value("opt:s5.before_after:noise_seed:auto", False)
        ks.set_value("opt:s5.before_after:noise_seed", seed)
        ks.wait_idle()
        shas.setdefault(seed, []).append(ks.eval_json("PANELS['B5'].plots['s5.before_after'].pd.trace(%r).y.tobytes().hex()[:4000]" % [n for n in names if "realization" in n or "noisy" in n or "draw" in n][0]))
    assert shas[1][0] == shas[1][1] and shas[1][0] != shas[2][0]                                        # the same seed gives the same draw, another seed another one


def test_scope5_the_lab_seed_edited_through_the_real_widget_redraws_the_draw_instead_of_leaving_it_current(demo):
    ks = demo
    ks.run("STORE.set_many({'generator.kind': 'cw', 'generator.phase_model': 'vco', 'rx.noise_enabled': True})")          # scene setup (the generator controls belong to the scope 1 panel)
    sel(ks, "B5", "s5.before_after")
    ks.set_value("opt:s5.before_after:noise", "realization")
    ks.wait_idle()
    pid = "PANELS['B5'].plots['s5.before_after']"
    assert ks.eval_json(f"{pid}.pd.status") == "EVALUATED" and ks.eval_json(f"{pid}.options['noise_seed']") is None
    name = [n for n in ks.eval_json(f"{pid}.pd.trace_names()") if "realization" in n][0]
    y0 = ks.eval_json(f"{pid}.pd.trace({name!r}).y.tobytes().hex()[:4000]")
    seed0 = ks.eval_json(f"{pid}.pd.value('noise_seed')")
    h5 = ks.eval_json("L.block_hash(STORE.state, 'B5')")
    ks.set_value("ctl:mixer.noise_seed", seed0 + 31337)                                                 # the real IntText of the scope-5 'Noise' group (the seed is not in the B5 hash)
    assert ks.eval_json("L.block_hash(STORE.state, 'B5')") == h5
    ks.wait_idle()
    assert badge(ks, "B5").startswith("CURRENT")
    assert ks.eval_json(f"{pid}.pd.value('noise_seed')") == seed0 + 31337 == ks.eval_json("_state('mixer.noise_seed')")      # the draw shown is the draw of the seed in the state
    y1 = ks.eval_json(f"{pid}.pd.trace({name!r}).y.tobytes().hex()[:4000]")
    assert y1 != y0
    fresh = ks.eval_json(f"CB.plot_data('s5.before_after', STORE.state, PANELS['B5'].display_results(), {pid}.options).trace({name!r}).y.tobytes().hex()[:4000]")
    assert fresh == y1                                                                                    # bit for bit the compute layer's draw of the displayed state

# ============================================================================================================ scope 6
def test_scope6_the_image_ratio_shown_is_the_closed_form_of_the_configured_imbalance(demo):
    ks = demo
    ks.set_value("ctl:mixer.iq_gain_error", 0.05)
    ks.set_value("ctl:mixer.iq_phase_error_rad", 0.03)
    ks.wait_idle()
    isr = IQ.image_ratio(0.05, 0.03).image_to_signal_ratio_db                                         # fmcwsim.iq called directly in THIS process
    assert abs(isr) > 20.0
    tbl = ks.text("view:B6:derived")
    assert U.eng_format(float(isr), "dB") in tbl and "isr_db_model" in tbl
    assert ks.eval_json("PANELS['B6'].derived()['isr_db_model'].status") == "MODEL"                    # a linear-model prediction, never a measurement
    row = [m for m in re.finditer(r"isr_db_model\s+(\S+ dB)\s+(\w+)", tbl)]
    assert row and row[0].group(2) == "MODEL"
    assert "NOT EVALUATED" in ks.text("view:B6:physical") and "leakage_feedthrough" in ks.text("view:B6:physical")      # leakage: supported by the engine, not drawn


def test_scope6_real_architecture_has_no_q_channel_and_the_iq_plane_collapses(demo):
    ks = demo
    sel(ks, "B6", "s6.iq_plane")
    assert ks.eval_json("PANELS['B6'].plots['s6.iq_plane'].pd.trace_names()")[0].startswith("z = I + jQ")
    ks.set_value("ctl:mixer.architecture", "real")
    assert badge(ks, "B6").startswith("STALE")
    ks.wait_idle()
    names = ks.eval_json("PANELS['B6'].plots['s6.iq_plane'].pd.trace_names()")
    assert names[0].startswith("I (real channel)")
    z = ks.eval_json("[(a.real, a.imag) for a in PANELS['B6'].plots['s6.iq_plane'].pd.trace(%r).y[:50]]" % names[0])
    fin = [(a, b) for a, b in z if a == a]                                                               # a == a: the point exists (I is not NaN)
    assert len(fin) > 30 and all(b == 0.0 for _a, b in fin)                                              # Q does not exist: 0 by construction wherever the point exists
    assert len(fin) < len(z) and all(b != b for a, b in z if a != a)                                     # a masked instant (ramp restart) is a gap in BOTH parts, never a point at Q = 0 (ped-fc-NEW1)
    assert "complex_z" in ks.text("view:B6:physical") and "NOT EVALUATED" in ks.text("view:B6:physical")
    sel(ks, "B6", "s6.iq_overlay")
    assert ks.eval_json("PANELS['B6'].plots['s6.iq_overlay'].pd.status") in ("EVALUATED", "NOT_EVALUATED")
    ks.set_value("ctl:mixer.architecture", "iq")
    ks.wait_idle()
    assert ks.eval_json("PANELS['B6'].plots['s6.iq_overlay'].pd.status") == "EVALUATED"


def test_scope6_iq_plane_equal_axes_and_the_two_figures_of_the_spectra(demo):
    ks = demo
    sel(ks, "B6", "s6.iq_plane")
    assert ks.eval_json("PANELS['B6'].plots['s6.iq_plane'].views[0].spec.panels[0].equal_axis")
    assert ks.eval_json("PANELS['B6'].plots['s6.iq_plane'].views[0].spec.xlabel") == "I" and ks.eval_json("PANELS['B6'].plots['s6.iq_plane'].views[0].spec.panels[0].ylabel") == "Q"
    sel(ks, "B6", "s6.spectra")
    assert ks.eval_json("len(PANELS['B6'].plots['s6.spectra'].views)") == 2                              # outputs in baseband, inputs in the equivalent baseband: two x domains
    ks.set_value("opt:s6.spectra:scale", "db")
    ks.wait_idle()
    assert ks.eval_json("PANELS['B6'].plots['s6.spectra'].views[0].readout_rows()[0].y_unit") == "dB"
    ks.set_value("opt:s6.spectra:inputs", False)
    ks.wait_idle()
    assert ks.eval_json("PANELS['B6'].plots['s6.spectra'].views[1].widget.layout.display") == "none"


def test_scope6_the_scaled_scene_draws_the_rf_waveform_and_the_laboratory_class_scene_says_it_cannot(demo):
    ks = demo
    sel(ks, "B6", "s6.rf_lo")
    ks.set_value("opt:s6.rf_lo:signal_view", "rf_waveform")
    ks.wait_idle()
    assert ks.eval_json("PANELS['B6'].plots['s6.rf_lo'].pd.status") == "EVALUATED" and ks.eval_json("PANELS['B6'].plots['s6.rf_lo'].pd.view") == "rf_waveform"
    names = ks.eval_json("PANELS['B6'].plots['s6.rf_lo'].pd.trace_names()")
    assert any("RF" in n for n in names) and any("LO" in n for n in names)
    ks.run("STORE.replace(L.default_state('lab_class_example'))")                                        # the laboratory-class carrier is never sampled
    assert "NOT_EVALUATED" in " ".join(o[0] for o in ks.eval_json("PANELS['B6'].plots['s6.rf_lo'].option_rows['signal_view'].widget.options"))
    ks.set_value("opt:s6.rf_lo:signal_view", "phasor")


# ============================================================================================================ blocks, modes, refusals
def test_a_refused_upstream_block_is_shown_with_its_root_cause_and_recovers(demo):
    ks = demo
    sel(ks, "B5", "s5.echoes_sum")
    ks.set_value("ctl:propagation.clutter", "requested")                                                # clutter is DEFERRED
    assert badge(ks, "B4").startswith("NOT EVALUATED") and "upstream B3" in badge(ks, "B4") and "clutter" in ks.text("view:B4:status")
    txt = ks.text("view:s5.echoes_sum:reasons")
    assert "clutter" in txt and "R-CLUTTER" in txt and "upstream B3" in txt
    assert ks.get("bar-B5-run", "disabled") is True and ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].views[0].widget.layout.display") == "none"
    assert "NOT EVALUATED" in ks.text("view:B5:status")
    ks.set_value("ctl:propagation.clutter", "none")
    ks.wait_idle()
    assert badge(ks, "B5").startswith("CURRENT") and ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].views[0].widget.layout.display") == ""


def test_isolated_mode_keeps_the_scope_on_the_canonical_upstream(demo):
    ks = demo
    ks.set_value("ctl:mode", "isolated")
    ks.wait_idle()
    assert badge(ks, "B5").startswith("CURRENT")
    sel(ks, "B5", "s5.echoes_sum")
    assert "ISOLATED" in ks.text("view:s5.echoes_sum:note") and ks.eval_json("PANELS['B5'].plots['s5.echoes_sum'].pd.mode") == "isolated"
    n = ks.eval_json("[CTRL.count('compute', b) for b in ('B4', 'B5', 'B6')]")
    ks.run("STORE.set('generator.bandwidth_hz', 0.8 * STORE.state.generator.bandwidth_hz)")            # an upstream change does not move the isolated hashes
    ks.wait_idle()
    assert ks.eval_json("[CTRL.count('compute', b) for b in ('B4', 'B5', 'B6')]") == n and badge(ks, "B5").startswith("CURRENT")
    ks.set_value("ctl:mode", "integrated")
    assert badge(ks, "B5").startswith("STALE")
    ks.wait_idle()
    assert badge(ks, "B5").startswith("CURRENT") and "ISOLATED" not in ks.text("view:s5.echoes_sum:note")


def test_the_laboratory_class_scene_needs_the_run_button_and_never_shows_a_stale_result_as_current(ks):
    build(ks, "lab_class_example")
    try:
        assert badge(ks, "B4").startswith("NOT COMPUTED") and ks.eval_json("CTRL.count('compute', 'B4')") == 0
        assert "cost class: run" in ks.text("bar-B4-cost")
        sel(ks, "B4", "s4.signals")
        assert "press Run" in ks.text("view:s4.signals:reasons") and "press Run" in ks.text("view:B4:status")
        assert ks.eval_json("[v.widget.layout.display for v in PANELS['B4'].plots['s4.signals'].views]") in ([], ["none"])
        ks.click("bar-B4-run")
        assert badge(ks, "B4").startswith("CURRENT") and ks.eval_json("CTRL.count('compute', 'B4')") == 1
        st = L.default_state("lab_class_example")
        assert f"hash {L.block_hash(st, 'B4')[:12]} (current)" in ks.text("bar-B4-footer")
        assert ks.eval_json("PANELS['B4'].plots['s4.signals'].pd.status") == "EVALUATED"
        sel(ks, "B4", "s4.velocity_doppler")
        # the 0.2 Hz oscillation of the researcher: f_m is the MECHANICAL frequency; the peak speed is 2 pi f_m x_r and the first-order peak Doppler 2 v / lambda at the band-centre carrier
        tbl = ks.text("view:B4:derived")
        vpk = 2 * np.pi * 0.2 * 3.0e-3
        assert U.eng_format(vpk, "m/s") in tbl and U.eng_format(0.2, "Hz") in tbl
        ks.set_value("ctl:targets[t1].range_m", 1.7)
        ks.wait_idle()
        assert badge(ks, "B4").startswith("STALE") and ks.eval_json("CTRL.count('compute', 'B4')") == 1             # an expensive block is not recomputed by a change
        assert ks.eval_json("PANELS['B4'].plots['s4.velocity_doppler'].views[0].overlay") == "STALE" and "STALE" in ks.text("view:s4.velocity_doppler:status")
        ks.click("bar-B4-run")
        assert badge(ks, "B4").startswith("CURRENT") and ks.eval_json("PANELS['B4'].plots['s4.velocity_doppler'].views[0].overlay") is None
    finally:
        assert ks.eval_json("[str(e) for e in CTRL.debouncer.errors]") == [] and ks.eval_json("CTRL.errors") == {}


def test_the_oscilloscope_feed_and_the_text_widgets(demo):
    ks = demo
    for b in ("B4", "B5", "B6"):
        ks.run(f"PANELS[{b!r}].render_all()")
    src = ks.eval_json("sorted({e.source for e in CTRL.registry.entries()})")
    assert "s4.signals" in src and "s5.before_after#2" in src and "s6.iq_plane" in src and len(src) >= 17
    ks.set_value("ctl:mixer.iq_gain_error", 0.02)
    assert ks.eval_json("sorted({e.source for e in CTRL.registry.entries() if e.stale})") == sorted(
        v for v in src if v.startswith("s6.") or v == "s6.spectra#2")                                   # exactly the scope 6 traces are flagged obsolete
    ks.wait_idle()
    assert ks.eval_json("[e.source for e in CTRL.registry.entries() if e.stale]") == []
    # the pedagogical text: the question line of each plot is visible, the seven-item explanation is a collapsed accordion
    q = ks.text("view:s4.signals:question")
    assert q.startswith("Question.") and len(q) > 40
    assert ks.eval_json("PANELS['B4'].plots['s4.signals'].explanation._lab_tag") == "plot-text:s4.signals"
    assert ks.eval_json("PANELS['B4'].plots['s4.signals'].explanation.selected_index") is None
    assert ks.eval_json("PANELS['B4'].theory.selected_index") is None and ks.eval_json("PANELS['B4'].theory.children[0].selected_index") is None
    assert "Experiments to try" in ks.eval_json("PANELS['B4'].experiments.get_title(0)")
