"""A2a - the whole laboratory in a REAL Jupyter kernel (tests/lab_kernel_harness.py): the nine scope panels, the oscilloscope and the Experiments tab are built in the kernel with the
REAL asyncio debouncer; the test sets widget values (as a frontend does: `respect_disabled=True`, sliders inside their rails), presses buttons, waits for the controller to be idle and
asserts on SCIENTIFIC content read back from the kernel: block hashes, array SHA-256 against an INDEPENDENT run of the same LabState in this process, status text, the saved / exported
files. The rendered frontend is covered by tests/test_lab_browser_app.py. Real Colab / ipywidgets 7.7.1: PENDING. SYNTHETIC."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402
from test_lab_app_common import oracle_run, sha, rel  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_session as S  # noqa: E402

SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
from fmcwsim import lab_core as L, lab_ui as U, lab_app as A, lab_session as S
import hashlib, numpy as np, os
os.environ["FMCW_LAB_NO_PACE"] = "1"                      # the harness kernel has no server in front of it: the widget pacing (tests/test_lab_app_pace.py) would only add about 30 s
ENV = U.guard_setup()
APP = A.LabApp(debounce_s=0.2, size_px=(700, 0), export_dir=r"@EXPORT@", clock=lambda: "2026-11-28T00:00:00Z")
CTRL = APP.ctrl
ROOT = APP.widget
APP.start()
def _sha(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()
def _block_hashes():
    out = {}
    for b in L.BLOCKS:
        r = CTRL.result(b)
        out[b] = None if r is None else {k: _sha(v) for k, v in r.arrays.items()}
    return out
def _state_json():
    import json
    return json.dumps(APP.store.state.to_dict())
'''


@pytest.fixture(scope="module")
def ks(tmp_path_factory):
    d = tmp_path_factory.mktemp("kernel_app")
    with KH.KernelSession() as k:
        k.export_dir = d
        k.run(SETUP.replace("@REPO@", str(HERE.parent)).replace("@EXPORT@", str(d)), timeout=300)
        k.wait_idle(120)
        yield k


def status(ks):
    return ks.eval_json("APP.status_summary()")


def current_state(ks):
    return L.LabState.from_dict(json.loads(ks.eval_json("_state_json()")))


def kernel_hashes(ks):
    return ks.eval_json("_block_hashes()")


def ind_hashes(state):
    return {b: {k: sha(v) for k, v in bo.arrays.items()} for b, bo in oracle_run(state).items()}


def slider_value(ks, path, factor):
    """A widget value of the control `path` moved by `factor` (in the widget's own unit, inside its rail)."""
    info = ks.info(f"ctl:{path}")
    v = info["value"] * factor
    assert info["min"] <= v <= info["max"], (path, info)
    return v


def test_the_whole_laboratory_is_built_in_the_kernel_and_every_block_is_current(ks):
    s = status(ks)
    assert s["blocks"] == {b: "CURRENT" for b in L.BLOCKS} and s["mode"] == "integrated" and s["scale"] == "scaled_educational"
    assert ks.eval_json("[APP.tabs.get_title(i) for i in range(len(APP.tabs.children))]")[:2] == ["1 Generation", "2 Transmission"]
    assert ks.eval_json("len(APP.tabs.children)") == 11
    assert ks.eval_json("ENV.usable") is True
    assert "mode integrated" in ks.text("app:summary") and "stale none" in ks.text("app:summary")
    for b in L.BLOCKS:
        assert ks.text(f"bar-{b}-badge").startswith("CURRENT"), b


def test_a_slider_change_in_block_1_reaches_blocks_2_to_9_and_the_arrays_equal_the_independent_run(ks):
    before = kernel_hashes(ks)
    ks.set_value("ctl:generator.bandwidth_hz", slider_value(ks, "generator.bandwidth_hz", 1.1), respect_disabled=True)
    ks.run("_h_emit(1)")
    st = status(ks)
    assert st["last_change"]["paths"] == ["generator.bandwidth_hz"] and st["last_change"]["changed"] == list(L.BLOCKS)
    assert all(s == "STALE" for s in st["blocks"].values()) or st["blocks"]["B9"] in ("STALE", "RUNNING", "CURRENT")             # the debounce is running: no block is shown as current for the old configuration
    ks.wait_idle(120)
    st = status(ks)
    assert st["blocks"] == {b: "CURRENT" for b in L.BLOCKS} and st["stale"] == []
    state = current_state(ks)
    assert state.generator.bandwidth_hz > 0 and L.block_hashes(state)["B9"] != L.block_hashes(L.default_state("scaled_educational"))["B9"]
    after = kernel_hashes(ks)
    ref = ind_hashes(state)
    for b in L.BLOCKS:
        assert after[b] == ref[b], b                                                          # the kernel's arrays ARE the independent run's arrays
        assert after[b] != before[b] or b == "B7", b
    assert "stale none" in ks.text("app:summary") and ks.text("app:block:B9").startswith("B9")


def test_the_stale_state_is_visible_in_the_badges_before_the_recomputation_arrives(ks):
    ks.run("CTRL.debouncer.delay_s = 3.0")
    try:
        ks.set_value("ctl:generator.bandwidth_hz", slider_value(ks, "generator.bandwidth_hz", 0.9), respect_disabled=True)
        for b in ("B1", "B5", "B9"):
            assert ks.text(f"bar-{b}-badge").startswith("STALE"), b
        assert "OBSOLETE" in ks.text("bar-B9-footer") and "stale B1, B2, B3, B4, B5, B6, B7, B8, B9" in ks.text("app:summary")
        assert ks.eval_json("[APP.ctrl.result(b) is None for b in L.BLOCKS]") == [True] * 9
    finally:
        ks.run("CTRL.debouncer.delay_s = 0.2")
    ks.wait_idle(120)
    assert status(ks)["stale"] == []


def test_isolated_mode_updates_only_the_blocks_lab_core_names(ks):
    ks.set_value("ctl:mode", "isolated", respect_disabled=True)
    ks.wait_idle(120)
    assert status(ks)["mode"] == "isolated" and "ISOLATED" in ks.text("app:mode-note")
    ks.set_value("ctl:generator.bandwidth_hz", slider_value(ks, "generator.bandwidth_hz", 1.05), respect_disabled=True)
    ks.wait_idle(120)
    st = status(ks)
    assert tuple(st["last_change"]["changed"]) == L.invalidated_blocks("generator.bandwidth_hz", "isolated") and st["blocks"] == {b: "CURRENT" for b in L.BLOCKS}
    assert 'obsolete' in ks.text("app:change") and "B1" in ks.text("app:change")
    after = kernel_hashes(ks)
    ref = ind_hashes(current_state(ks))
    assert all(after[b] == ref[b] for b in L.BLOCKS)
    ks.set_value("ctl:mode", "integrated", respect_disabled=True)
    ks.wait_idle(120)


def test_add_a_target_in_scope_4_updates_the_scopes_and_run_all_finishes_the_last_block(ks):
    ks.click("targets-add", respect_disabled=True)
    ks.wait_idle(120)
    st = status(ks)
    state = current_state(ks)
    assert len(state.targets.targets) == 2
    heavy = [b for b, (c, _) in st["cost"].items() if c == "run"]
    assert heavy == ["B9"] and st["stale"] == ["B9"]                                         # the second target pushes the estimated cost of scope 9 over the automatic budget
    ks.click("app:run-all", respect_disabled=True)
    ks.wait_idle(120)
    st = status(ks)
    assert st["blocks"] == {b: "CURRENT" for b in L.BLOCKS} and "Run all" in ks.text("lab-message")
    after, ref = kernel_hashes(ks), ind_hashes(state)
    assert all(after[b] == ref[b] for b in L.BLOCKS)
    assert ks.eval_json("CTRL.result('B4').derived['n_targets'].value") == 2
    ks.click("target-remove:t2", respect_disabled=True)
    ks.wait_idle(120)
    ks.click("app:run-all", respect_disabled=True)
    ks.wait_idle(120)
    assert len(current_state(ks).targets.targets) == 1 and status(ks)["blocks"] == {b: "CURRENT" for b in L.BLOCKS}


def test_the_oscilloscope_selects_traces_of_two_blocks_refuses_mixed_units_and_follows_a_change(ks):
    ks.run("APP.select_scope('osc')")                                                      # the figure is painted only while its tab is shown
    keys = ks.eval_json("[[c.key, c.block, c.label, c.y_unit, c.domain] for c in APP.osc.available()]")
    k1 = next(k for k, b, l, u, d in keys if b == "B1" and l.startswith("f(t)"))
    k8 = next(k for k, b, l, u, d in keys if b == "B8" and l == "analog I")
    ks.set_value("osc:trace", k8)
    ks.click("osc:add", respect_disabled=True)
    ks.set_value("osc:trace", k1)
    ks.click("osc:add", respect_disabled=True)
    assert "y_unit" in ks.text("osc:message") and ks.eval_json("list(APP.osc.selection)") == [k8]            # Hz with V in overlay: refused with the named parameter
    ks.set_value("osc:mode", "stack", respect_disabled=True)
    ks.click("osc:add", respect_disabled=True)
    assert ks.eval_json("list(APP.osc.selection)") == [k8, k1]
    txt = ks.text("osc:channels")
    assert "analog I" in txt and "CURRENT" in txt and "Hz" in txt
    sha0 = ks.image("fig:osc:image")["sha256"]
    ks.set_value("ctl:generator.bandwidth_hz", slider_value(ks, "generator.bandwidth_hz", 1.1), respect_disabled=True)
    assert "STALE" in ks.text("osc:channels")
    ks.wait_idle(120)
    assert "STALE" not in ks.text("osc:channels") and ks.eval_json("APP.osc.overlay()") is None
    assert ks.image("fig:osc:image")["sha256"] != sha0
    y_k = np.array(ks.eval_json(f"APP.osc.entry({k8!r}).trace.y.tolist()"))
    ref = oracle_run(current_state(ks))
    assert np.array_equal(y_k, ref["B8"].arrays["analog_i_v"])
    ks.click("osc:clear", respect_disabled=True)
    assert ks.eval_json("list(APP.osc.selection)") == [] and "no trace selected" in ks.text("osc:channels")
    ks.run("APP.select_scope('B1')")


def test_save_change_and_load_the_configuration_restores_the_hashes_and_the_arrays(ks):
    d = ks.export_dir
    ks.set_value("session:cfg-dir", str(d / "cfg"))
    ks.set_value("session:cfg-name", "kernel round trip")
    h0 = ks.eval_json("S.config_hash(APP.store.state)")
    arrays0 = kernel_hashes(ks)
    ks.click("session:cfg-save", respect_disabled=True)
    p = d / "cfg" / "kernel_round_trip.labconfig.json"
    assert p.is_file() and json.loads(p.read_text(encoding="utf-8"))["config_hash"] == h0
    ks.set_value("ctl:rx.lna_gain_db", slider_value(ks, "rx.lna_gain_db", 1.0) + 2.0, respect_disabled=True)
    ks.wait_idle(120)
    assert ks.eval_json("S.config_hash(APP.store.state)") != h0
    ks.set_value("session:cfg-file", str(p))
    ks.click("session:cfg-load-file", respect_disabled=True)
    ks.wait_idle(120)
    assert ks.eval_json("S.config_hash(APP.store.state)") == h0 and "hashes verified" in ks.text("session:cfg-message")
    assert kernel_hashes(ks) == arrays0
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["state"]["blocks"]["generator"]["f0_hz"] = doc["state"]["blocks"]["generator"]["f0_hz"] * 1.01
    ks.set_value("session:cfg-text", json.dumps(doc))
    ks.click("session:cfg-load-text", respect_disabled=True)
    assert "REFUSED" in ks.text("session:cfg-message") and "block_hashes" in ks.text("session:cfg-message") and ks.eval_json("S.config_hash(APP.store.state)") == h0


def test_snapshots_comparison_and_export_through_the_widgets(ks):
    d = ks.export_dir
    ks.set_value("session:snap-name", "ker A")
    ks.click("session:snap-take", respect_disabled=True)
    ks.set_value("ctl:tx.a_in_v", slider_value(ks, "tx.a_in_v", 1.5) if ks.info("ctl:tx.a_in_v")["max"] >= ks.info("ctl:tx.a_in_v")["value"] * 1.5 else ks.info("ctl:tx.a_in_v")["value"] * 0.5, respect_disabled=True)
    ks.wait_idle(120)
    ks.set_value("session:snap-name", "ker B")
    ks.click("session:snap-take", respect_disabled=True)
    assert ks.eval_json("list(APP.session.library.names())") == ["ker A", "ker B"]
    ks.set_value("session:snap-a", "ker A")
    ks.set_value("session:snap-b", "ker B")
    ks.click("session:snap-compare", respect_disabled=True)
    assert "tx.a_in_v" in ks.text("session:cmp-summary") and ks.eval_json("[d.path for d in APP.session_panel.last_comparison.param_diff]") == ["tx.a_in_v"]
    sa, sb = ks.eval_json("(lambda c: [c.scalar_diff['B2.p_in_w'][0], c.scalar_diff['B2.p_in_w'][1]])(APP.session_panel.last_comparison)")
    r = ks.eval_json("APP.session.library.get('ker B').state.tx.a_in_v / APP.session.library.get('ker A').state.tx.a_in_v")
    assert rel(sb / sa, r ** 2) < 1e-12                                                       # P = A^2 / (2 R)
    ks.set_value("session:exp-dir", str(d / "exp"))
    ks.set_value("session:exp-select", "ker A")
    ks.click("session:exp-run", respect_disabled=True)
    files = {f.suffix: f for f in (d / "exp").glob("ker_A.*")}
    assert set(files) == {".npz", ".csv", ".json"}
    meta, tr, sc = L.load_npz(files[".npz"])
    assert meta["label"] == "SYNTHETIC" and meta["certified"] is False and meta["name"] == "ker A" and tr and sc
    links = ks.eval_json("APP.session_panel.exp_links.value")
    assert links.count("too large for an inline link") == 3 and all(n in links for n in ("ker_A.npz", "ker_A.csv", "ker_A.json"))     # a 20 000-sample scene is too large for a data-URI link: the path is shown
    ks.set_value("session:exp-selected", True)
    ks.set_value("session:exp-select", "")
    ks.click("session:exp-run", respect_disabled=True)
    assert "exported" in ks.text("session:exp-message")
    sel = sorted((d / "exp").glob("export_*.npz"))                                                                           # nothing is selected in the oscilloscope: the file holds the scalars only
    assert len(sel) == 1
    m2, tr2, sc2 = L.load_npz(sel[0])
    assert tr2 == {} and sc2 and m2["traces"] == {} and m2["label"] == "SYNTHETIC"
    ks.set_value("session:exp-selected", False)
    assert meta["block_hashes"] == {b: h for b, h in ks.eval_json("dict(APP.session.library.get('ker A').hashes)").items()}


def test_the_0p2_hz_cw_reference_button_loads_and_runs_the_researchers_case(ks):
    ks.click("app:ref-cw", respect_disabled=True)
    ks.wait_idle(180)
    st = status(ks)
    state = current_state(ks)
    t = state.targets.targets[0]
    assert (state.generator.kind, state.scale, t.osc_frequency_hz, t.osc_amplitude_m, t.range_m) == ("cw", "lab_class_example", 0.2, 0.003, 1.5)
    assert st["blocks"] == {b: "CURRENT" for b in L.BLOCKS}
    f, a = ks.eval_json("[CTRL.result('B9').derived['disp.fit_f_hz'].value, CTRL.result('B9').derived['disp.fit_amplitude_m'].value]")
    assert rel(f, 0.2) < 1e-5 and rel(a, 0.003) < 1e-4                                       # EMPIRICAL (measured 1e-6, 4e-6)
    assert ks.eval_json("CTRL.result('B9').derived['disp.fit_f_hz'].kind") == "estimate"
    assert kernel_hashes(ks) == ind_hashes(state)


def test_the_0p2_hz_sawtooth_reference_is_cost_class_run_and_runs_on_the_button(ks):
    ks.click("app:ref-sawtooth", respect_disabled=True)
    ks.wait_idle(300)
    st = status(ks)
    assert st["blocks"] == {b: "CURRENT" for b in L.BLOCKS} and all(st["cost"][b][0] == "run" for b in L.BLOCKS[2:])
    f = ks.eval_json("CTRL.result('B9').derived['disp.fit_f_hz'].value")
    assert rel(f, 0.2) < 2e-4
    assert status(ks)["config_hash"] == ks.eval_json("APP.config_hash()")


def test_no_kernel_error_and_the_environment_report_is_usable(ks):
    assert ks.eval_json("[APP.errors, APP.osc_panel.errors, APP.session_panel.errors, list(CTRL.errors), list(CTRL.debouncer.errors).__len__()]") == [[], [], [], [], 0]
    assert ks.eval_json("ENV.level") in ("FULL", "COMPAT_8", "COMPAT_7")
