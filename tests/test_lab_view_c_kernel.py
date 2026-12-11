"""A1c_view - the scope panels in a REAL Jupyter kernel (jupyter_client; the harness of tests/lab_kernel_harness.py): the real ipywidgets objects are driven by setting `.value` and calling
`Button.click()` (exactly what the frontend does), with the REAL asyncio debouncer of the kernel; the state, the stale indicator, the badge, the Image bytes, the derived-quantity text, the
refusal messages and the oscilloscope registry are read back and compared with an INDEPENDENT run of the compute layer in this (host) process, bit for bit (SHA-256 of the arrays) or by
closed forms. This verifies the kernel-side behaviour; the rendered frontend is covered by tests/test_lab_view_c_browser.py. Real Colab / ipywidgets 7.7.1: PENDING (not testable here)."""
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
import test_lab_view_c_common as H  # noqa: E402
from test_lab_view_c_common import K, L, T, U, V  # noqa: E402
from test_lab_view_c_panel import S7_NEW, S8_NEW, S9_NEW, s9_context  # noqa: E402

REPO = HERE.parent
SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
import hashlib
import numpy as np
from fmcwsim import lab_core as L, lab_chain as C, lab_compute_c as K, lab_text_c as T, lab_ui as U, lab_view_c as V
ENV = U.guard_setup(print_fn=lambda *a: None)
def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
def plot_sha(pid):
    p = PANEL.slots[pid].plot
    return _sha(*[a for s in p.series for a in (s.x, s.y)], *[i.z for i in p.images]) if p is not None and p.evaluated else None
def status():
    return {"block": PANEL.status(), "overlay": PANEL.block_overlay, "pending": list(CTRL.debouncer.pending()), "fresh": PANEL.fresh()}
'''
BUILD = r'''
ST = @STATE@
LAB = V.ScopeLab("@SCOPE@", state=ST, debounce_s=@DEB@, options=@OPTIONS@)
ROOT, CTRL, PANEL, STORE = LAB.root, LAB.ctrl, LAB.panel, LAB.store
LAB.start()
'''
SHORT = 'L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), [("record.n_samples", 5000)])'
FULL = 'L.preset_state("ref_sawtooth_iq_single_scaled_if")'


def start(ks, scope, state_expr, deb=0.5, options="None"):
    ks.run(SETUP.replace("@REPO@", str(REPO)))
    ks.run(BUILD.replace("@SCOPE@", scope).replace("@STATE@", state_expr).replace("@DEB@", str(deb)).replace("@OPTIONS@", options), timeout=240)
    ks.wait_idle(120)


def sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def oracle_sha(pid, state, options=None, explicit=False):
    p = H.oracle_plot(pid, state, options, explicit=explicit)
    assert p.evaluated, (pid, p.status, p.reason)
    return sha(*[a for s in p.series for a in (s.x, s.y)], *[i.z for i in p.images])


def host_state(expr: str):
    return eval(expr, {"L": L})


@pytest.fixture(scope="module")
def ks7():
    with KH.KernelSession() as ks:
        start(ks, "S7", SHORT)
        yield ks


@pytest.fixture(scope="module")
def ks8():
    with KH.KernelSession() as ks:
        start(ks, "S8", SHORT)
        yield ks


@pytest.fixture(scope="module")
def ks9():
    with KH.KernelSession() as ks:
        start(ks, "S9", FULL, deb=0.5)
        yield ks


# ============================================================================================================ the panel is built from real widgets and tags
def test_the_widgets_exist_with_the_tags_of_the_registry(ks7):
    tags = set(ks7.tags())
    for s in K.controls("S7", H.short_saw()):
        assert f"ctl:{s.path}" in tags, s.path
    for s in K.view_controls("S7"):
        assert f"view:{s.path.split('.', 1)[1]}" in tags
    for pid in K.plot_ids("S7"):
        assert {f"fig:{pid}:image", f"fig:{pid}:cursor", f"fig:{pid}:xrange", f"plot-text:{pid}", f"plot-status:{pid}", f"plot:{pid}"} <= tags, pid
    assert {"bar-B7-badge", "bar-B7-run", "scope:S7:tabs", "scope:S7:derived", "scope:S7:conditions", "scope:S7:validity", "scope:S7:mode"} <= tags
    assert ks7.eval_json("ENV.usable") is True and ks7.eval_json("status()")["block"] == "CURRENT"
    assert ks7.eval_json("[type(w).__name__ for w in [PANEL.tabs, PANEL.slots['s7_response'].view.image]]") == ["Tab", "Image"]


# ============================================================================================================ a real change: stale, debounce, recomputation, compared with the oracle
def test_slider_sets_the_state_marks_stale_and_the_recomputation_equals_the_oracle(ks7):
    st0 = H.short_saw()
    ks7.run("PANEL.show('s7_spectrum')")
    sha0 = ks7.image("fig:s7_spectrum:image")["sha256"]
    assert ks7.eval_json("plot_sha('s7_spectrum')") == oracle_sha("s7_spectrum", st0)
    r = ks7.run("w = CTRL.rows['if_chain.lpf_fc_hz'].widget\nw.value = 2.0\n_h_emit(dict(status(), fc=CTRL.state.if_chain.lpf_fc_hz, badge=_h_plain(CTRL.bars['B7'].badge.value), overlay=PANEL.slots['s7_spectrum'].view.overlay))")
    out = r.json()
    assert out["fc"] == 2000.0 and out["block"] == "STALE" and out["overlay"] == "STALE" and out["pending"] == ["auto"] and not out["fresh"] and out["badge"].startswith("STALE")
    assert ks7.info("bar-B7-badge")["text"].startswith("STALE") and "STALE" in ks7.text("fig:s7_spectrum:flag")
    sha_stale = ks7.image("fig:s7_spectrum:image")["sha256"]
    assert sha_stale != sha0                                                    # the obsolete figure is redrawn with the watermark
    ks7.wait_idle()
    assert ks7.eval_json("status()") == {"block": "CURRENT", "overlay": None, "pending": [], "fresh": True}
    assert ks7.text("bar-B7-badge").startswith("CURRENT") and ks7.text("fig:s7_spectrum:flag") == ""
    st1 = L.set_fields(st0, [("if_chain.lpf_fc_hz", 2000.0)])
    for pid in K.plot_ids("S7"):
        assert ks7.eval_json(f"plot_sha({pid!r})") == oracle_sha(pid, st1), pid
    sha1 = ks7.image("fig:s7_spectrum:image")["sha256"]
    assert sha1 not in (sha0, sha_stale)
    d = H.oracle_derived("S7", st1)
    txt = ks7.text("scope:S7:derived")
    for name in V.KEY_DERIVED["S7"]:
        if name in d and isinstance(d[name].value, (float, int)) and not isinstance(d[name].value, bool):
            assert V.format_value(d[name].value, d[name].unit) in txt, name
    # the corner of the response plot is the new cutoff (closed form: the marker is the control value)
    assert ks7.eval_json("[v.x for v in PANEL.slots['s7_response'].plot.vlines if v.name == 'low-pass corner'][0]") == 2000.0
    ks7.run("w.value = 3.0")
    ks7.wait_idle()
    assert ks7.eval_json("plot_sha('s7_spectrum')") == oracle_sha("s7_spectrum", st0)


def test_every_s7_control_changes_the_intended_field_in_the_kernel(ks7):
    ks7.run("STORE.replace(ST)")
    ks7.wait_idle()
    for path, new in S7_NEW.items():
        row_widget_value = ks7.eval_json(f"CTRL.rows[{path!r}].to_widget({new!r})")
        auto = f"ctl:{path}:auto"
        if auto in ks7.tags():
            ks7.set_value(auto, False)
        ks7.set_value(f"ctl:{path}", row_widget_value)
        got = ks7.eval_json(f"L.get_field(CTRL.state, {path!r})")
        assert got == new or got == pytest.approx(new, rel=1e-12), (path, got, new)
    assert ks7.eval_json("CTRL.state.if_chain.enabled") is False
    ks7.run("CTRL.debouncer.cancel(); STORE.replace(ST)")
    ks7.wait_idle()
    assert ks7.eval_json("status()")["block"] == "CURRENT"


def test_a_view_option_never_invalidates_and_changes_the_plot(ks7):
    st0 = H.short_saw()
    ks7.run("PANEL.show('s7_spectrum')")
    h0 = ks7.eval_json("L.block_hash(STORE.state, 'B7')")
    sha0 = ks7.image("fig:s7_spectrum:image")["sha256"]
    out = ks7.run("CTRL.rows  # noqa\nw = _h_find(tag='view:s7_spectrum_window')\nw.value = 'rectangular'\n_h_emit(dict(status(), hash=L.block_hash(STORE.state, 'B7')))").json()
    assert out["block"] == "CURRENT" and out["hash"] == h0 and out["pending"] == ["view:S7"]
    ks7.wait_idle()
    assert ks7.eval_json("status()")["block"] == "CURRENT" and ks7.eval_json("L.block_hash(STORE.state, 'B7')") == h0
    assert ks7.image("fig:s7_spectrum:image")["sha256"] != sha0
    assert ks7.eval_json("plot_sha('s7_spectrum')") == oracle_sha("s7_spectrum", st0, {"s7_spectrum_window": "rectangular"})
    bad = ks7.run("w = _h_find(tag='view:s7_stft_segment:auto')\nw.value = False\nw2 = _h_find(tag='view:s7_stft_segment')\nw2.value = 2\n_h_emit(dict(seg=PANEL.holder.options.s7_stft_segment, err=_h_plain(_h_find(tag='view:s7_stft_segment:error').value)))").json()
    assert bad["seg"] == V.VIEW_START["s7_stft_segment"] and "options.s7_stft_segment" in bad["err"]
    ks7.run("PANEL.holder.reset()")
    ks7.wait_idle()
    assert ks7.eval_json("plot_sha('s7_spectrum')") == oracle_sha("s7_spectrum", st0)


def test_zoom_cursor_and_visibility_buttons_work_on_the_plot_view(ks7):
    st0 = H.short_saw()
    ks7.run("PANEL.show('s7_spectrum')\nV_ = PANEL.slots['s7_spectrum'].view\nV_.reset()")
    full = ks7.eval_json("list(V_.xlim())")
    ks7.click("fig:s7_spectrum:zoom-in")
    z = ks7.eval_json("list(V_.xlim())")
    assert (z[1] - z[0]) == pytest.approx(0.5 * (full[1] - full[0]), rel=1e-12)
    ks7.click("fig:s7_spectrum:reset")
    assert ks7.eval_json("list(V_.xlim())") == full
    ks7.set_value("fig:s7_spectrum:cursor", 250)
    cx = ks7.eval_json("V_.cursor_x")
    pl = H.oracle_plot("s7_spectrum", st0)
    txt = ks7.text("fig:s7_spectrum:readout")
    for s in pl.series:
        j = int(np.argmin(np.abs(s.x - cx)))                                  # brute-force nearest sample of the oracle's full-resolution array
        assert U.eng_format(float(s.y[j]), s.y_unit) in txt and f"(sample {j})" in txt, s.name
    ks7.set_value("fig:s7_spectrum:show:output", False)
    assert "output" not in [r["label"] for r in ks7.eval_json("[dict(label=r.label) for r in V_.readout_rows()]")]
    ks7.set_value("fig:s7_spectrum:show:output", True)
    n = ks7.eval_json("len(U.TRACE_REGISTRY.entries())")
    assert n >= len(pl.series)


def test_inactive_fields_are_disabled_with_the_reason_in_the_kernel(ks7):
    ks7.run("STORE.replace(ST)")
    ks7.wait_idle()
    info = ks7.info("ctl:if_chain.hpf_fc_hz")
    assert info["disabled"] is True
    reason = ks7.eval_json("CTRL.rows['if_chain.hpf_fc_hz'].reason")
    assert reason.startswith("inactive") and "hpf_enabled" in reason
    assert "if_chain.hpf_fc_hz" in ks7.text("scope:S7:disabled")
    ks7.set_value("ctl:if_chain.hpf_enabled", True)
    assert ks7.info("ctl:if_chain.hpf_fc_hz")["disabled"] is False and "hpf_fc_hz" not in ks7.text("scope:S7:disabled")
    ks7.run("CTRL.debouncer.cancel(); STORE.replace(ST)")
    ks7.wait_idle()
    # a refused value is not applied and says why
    out = ks7.run("w = CTRL.rows['if_chain.lpf_order'].widget\nw.value = 99\n_h_emit(dict(order=CTRL.state.if_chain.lpf_order, err=CTRL.rows['if_chain.lpf_order'].error, msg=_h_plain(CTRL.message.value)))").json()
    assert out["order"] == 2 and out["err"] and "REFUSED" in out["msg"]
    ks7.run("w.value = 2")


def test_validity_predicates_are_shown_for_the_configuration(ks7):
    ks7.run("STORE.replace(ST)")
    ks7.wait_idle()
    exp = T.evaluate_conditions("S7", H.short_saw(), V.scope_extras("S7", H.short_saw(), H.oracle_run(H.short_saw()), None))
    txt = ks7.text("scope:S7:conditions")
    for r in exp:
        assert r.cid in txt and r.status in txt
    ks7.set_value("ctl:if_chain.lpf_fc_hz", 6.0)                                # 6 kHz > f_s / 2 = 4 kHz of the scaled scene: 'analog filter protects the sampler' is violated
    ks7.wait_idle()
    assert "S7-C6" in ks7.text("scope:S7:validity") and ks7.eval_json("[r.status for r in PANEL.conditions if r.cid == 'S7-C6']") == ["VIOLATED"]
    ks7.run("CTRL.debouncer.cancel(); STORE.replace(ST)")
    ks7.wait_idle()


# ============================================================================================================ scope 8 in a kernel
def test_every_s8_control_changes_the_intended_field_and_the_examples_set_the_converter(ks8):
    for path, new in S8_NEW.items():
        w = ks8.eval_json(f"CTRL.rows[{path!r}].to_widget({new!r})")
        if f"ctl:{path}:auto" in ks8.tags():
            ks8.set_value(f"ctl:{path}:auto", False)
        ks8.set_value(f"ctl:{path}", w)
        got = ks8.eval_json(f"L.get_field(CTRL.state, {path!r})")
        assert got == new or got == pytest.approx(new, rel=1e-12), (path, got, new)
    ks8.run("CTRL.debouncer.cancel(); STORE.replace(ST)")
    ks8.wait_idle()
    for ex, vref in (("10 bit, 5 V reference, unipolar", 5.0), ("10 bit, 1.1 V reference, unipolar", 1.1)):
        ks8.set_value("adc-example", ex)
        ks8.click("adc-example-apply")
        ks8.wait_idle()
        a = ks8.eval_json("[CTRL.state.adc.n_bits, CTRL.state.adc.v_ref_v, CTRL.state.adc.input_range, CTRL.state.adc.offset_v]")
        assert a == [10, vref, "unipolar", 0.5 * vref]
        assert ks8.eval_json("status()")["block"] == "CURRENT"
        assert U.eng_format(vref / 1024, "V") in ks8.text("scope:S8:derived") and ks8.eval_json("PANEL.derived['code_count'].value") == 1024
        assert ks8.eval_json("plot_sha('s8_quantized')") == oracle_sha("s8_quantized", H.short_saw(("adc.n_bits", 10), ("adc.v_ref_v", vref), ("adc.input_range", "unipolar"), ("adc.offset_v", 0.5 * vref)))
    assert "applied" in ks8.text("adc-example-message")
    ks8.run("STORE.replace(ST)")
    ks8.wait_idle()


# ============================================================================================================ scope 9 in a kernel: Run, routes, CFAR
def test_scope_9_run_button_routes_and_the_cfar_run(ks9):
    assert ks9.eval_json("status()")["block"] == "CURRENT"
    st = H.preset(H.SAW)
    for pid in ("s9_matrix", "s9_range_profile", "s9_doppler", "s9_displacement", "s9_motion_spectrum"):
        assert ks9.eval_json(f"plot_sha({pid!r})") == oracle_sha(pid, st), pid
    assert ks9.eval_json("[PANEL.slots[p].plot.status for p in ('s9_rd_map', 's9_range_time', 's9_cfar')]") == ["NOT_APPLICABLE"] * 3
    assert ks9.eval_json("list(PANEL.tab_ids)") == ["s9_matrix", "s9_range_profile", "s9_doppler", "s9_displacement", "s9_motion_spectrum"]      # no tab for the plots the route cannot produce
    reason = ks9.text("scope:S9:not-offered")                                                       # ... they are listed with the reason instead
    assert "Range-Doppler" in reason and "does not produce this plot" in reason and "range_doppler" in reason
    # select the range-Doppler route: the block is stale (a 'run' block is NOT recomputed automatically), Run recomputes, the map appears
    ks9.set_value("ctl:dsp.route", "range_doppler")
    out = ks9.eval_json("status()")
    assert out["block"] == "STALE" and out["pending"] == []
    assert ks9.eval_json("PANEL.slots['s9_matrix'].view.overlay") == "STALE"
    ks9.click("bar-B9-run")
    ks9.wait_idle()
    assert ks9.eval_json("status()")["block"] == "CURRENT"
    st_rd = H.with_route(H.SAW, "range_doppler")
    assert ks9.eval_json("plot_sha('s9_rd_map')") == oracle_sha("s9_rd_map", st_rd)
    assert ks9.eval_json("PANEL.slots['s9_cfar'].plot.status") == "NEEDS_RUN" and ks9.info("plot-run:s9_cfar")["disabled"] is False
    # the engine refuses the default CFAR options by name; raised KNOWINGLY it runs
    ks9.click("plot-run:s9_cfar")
    assert ks9.eval_json("[PANEL.slots['s9_cfar'].plot.status, PANEL.slots['s9_cfar'].plot.parameter]") == ["REFUSED", "sum_rtol"] and "sum_rtol" in ks9.text("plot-status:s9_cfar")
    ks9.set_value("view:s9_cfar_sum_rtol:auto", False)
    ks9.set_value("view:s9_cfar_sum_rtol", 0.1)
    ks9.wait_idle()
    assert ks9.eval_json("PANEL.slots['s9_cfar'].plot.status") == "NEEDS_RUN"
    ks9.click("plot-run:s9_cfar")
    assert ks9.eval_json("PANEL.slots['s9_cfar'].plot.status") == "EVALUATED"
    assert ks9.eval_json("plot_sha('s9_cfar')") == oracle_sha("s9_cfar", st_rd, {"s9_cfar_sum_rtol": 0.1}, explicit=True)
    assert ks9.eval_json("sorted(PANEL.views())").count("s9_cfar.range_cut") == 1
    ks9.set_value("view:s9_cfar_pfa", 0.001)                                   # an option of the plot: the figure is obsolete until Run
    ks9.wait_idle()
    assert ks9.eval_json("[PANEL.slots['s9_cfar'].plot.status, PANEL.slots['s9_cfar'].view.overlay]") == ["NEEDS_RUN", "STALE"]
    ks9.run("PANEL.holder.reset()")
    ks9.set_value("ctl:dsp.route", "fmcw_displacement")
    ks9.click("bar-B9-run")
    ks9.wait_idle()
    assert ks9.eval_json("status()")["block"] == "CURRENT" and ks9.eval_json("plot_sha('s9_displacement')") == oracle_sha("s9_displacement", st)


def test_the_estimate_and_the_simulated_truth_are_labelled_in_the_derived_text(ks9):
    txt = ks9.text("scope:S9:derived")
    assert "SIMULATED TRUTH" in txt and "oscillation_frequency_hz" in txt and "simulated_oscillation_frequency_hz" in txt
    d = H.oracle_derived("S9", H.preset(H.SAW))
    for name in ("range_resolution_m", "doppler_resolution_hz", "velocity_resolution_mps", "oscillation_frequency_hz", "simulated_oscillation_frequency_hz"):
        assert V.format_value(d[name].value, d[name].unit) in txt, name
    assert ks9.eval_json("PANEL.derived['oscillation_frequency_hz'].value") == d["oscillation_frequency_hz"].value
    res = ks9.text("scope:S9:resolution")
    assert "Zero padding does not improve the physical resolution" in res


def test_a_cw_record_with_a_range_route_is_refused_with_the_engine_parameter():
    with KH.KernelSession() as ks:
        start(ks, "S9", 'L.set_fields(L.preset_state("ref_cw_iq_single_lab_if"), [("dsp.route", "range_doppler")])')
        assert ks.eval_json("PANEL.status()") == "REFUSED"
        assert ks.text("bar-B9-badge").startswith("REFUSED") and "dsp.route" in ks.text("bar-B9-badge")
        assert "dsp.route" in ks.text("plot-status:s9_doppler") and ks.eval_json("[PANEL.slots[p].view.widget.layout.display for p in PANEL.plot_ids]") == ["none"] * 10      # a REFUSED plot keeps its tab and names the parameter
        assert ks.eval_json("list(PANEL.tab_ids)") == ["s9_doppler", "s9_displacement", "s9_spectrogram", "s9_motion_spectrum"] and "Range-Doppler" in ks.text("scope:S9:not-offered")      # the plots a CW record cannot have get no tab
        assert ks.eval_json("[e.plot_id for e in U.TRACE_REGISTRY.entries()]") == []
        ks.set_value("ctl:dsp.route", "cw_displacement")
        ks.wait_idle()
        assert ks.eval_json("PANEL.status()") == "CURRENT" and ks.eval_json("PANEL.slots['s9_displacement'].plot.evaluated") is True
        d = H.oracle_derived("S9", H.preset(H.CWI))
        assert abs(ks.eval_json("PANEL.derived['oscillation_frequency_hz'].value") - 0.2) < 1e-4 and ks.eval_json("PANEL.derived['simulated_oscillation_frequency_hz'].value") == 0.2
        assert d["oscillation_frequency_hz"].value == ks.eval_json("PANEL.derived['oscillation_frequency_hz'].value")


def test_every_s9_control_changes_the_intended_field_in_the_kernel(ks9):
    """Each DSP field is set in a waveform / route context in which the engine parameter list holds it (`s9_context`): the preset is loaded into the kernel's store, the widget is set
    through its tag, the LabState field and the invalidated blocks are read back (the debounced recomputation is cancelled: this test is about the wiring)."""
    for path, new in S9_NEW.items():
        ctx = s9_context(path)
        ks9.run(f"CTRL.debouncer.cancel(); STORE.replace(L.LabState.from_json({ctx.to_json()!r})); CTRL.debouncer.cancel()")
        cur = ks9.eval_json(f"L.get_field(CTRL.state, {path!r})")
        if cur == new:
            new = (not new) if isinstance(new, bool) else (new * 1.1 if isinstance(new, float) else (new + 1 if isinstance(new, int) else None))
            if new is None:
                new = next(c for c in K.controls("S9", ctx) if c.path == path).choices[-1]
        w = ks9.eval_json(f"CTRL.rows[{path!r}].to_widget({new!r})")
        h_before = ks9.eval_json("L.block_hashes(CTRL.state)")
        if f"ctl:{path}:auto" in ks9.tags():
            ks9.set_value(f"ctl:{path}:auto", False)
        ks9.set_value(f"ctl:{path}", w)
        got = ks9.eval_json(f"L.get_field(CTRL.state, {path!r})")
        assert got == new or got == pytest.approx(new, rel=1e-12), (path, got, new)
        h_after = ks9.eval_json("L.block_hashes(CTRL.state)")
        changed = tuple(b for b in L.BLOCKS if h_before[b] != h_after[b])
        spec = next(c for c in K.controls("S9", ctx) if c.path == path)
        assert changed and set(changed) <= set(spec.invalidates("integrated")), (path, changed)
        ks9.run("CTRL.debouncer.cancel()")
    ks9.run("CTRL.debouncer.cancel(); STORE.replace(ST)")
    ks9.wait_idle()
