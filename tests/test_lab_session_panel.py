"""A2a - the Experiments tab (lab_session.SessionPanel) with REAL ipywidgets objects on the REAL nine-scope app (CW 0.2 Hz laboratory preset, manual debouncer): save / load of the
configuration (hash message, tamper refusal chip, the downloadable copy), snapshots with their list, comparison (summary, trace chooser, overlay figure, stack, interpolation),
restore / remove, export (files read back, download links decoded), the Colab button state. SYNTHETIC."""
import base64
import json
import re

import numpy as np
import pytest

from test_lab_app_common import make_app, reset_app, cold, plain
from fmcwsim import lab_core as L
from fmcwsim import lab_session as S

CW = "ref_cw_iq_single_lab_noif"


@pytest.fixture(scope="module")
def app():
    return make_app(preset=CW, clock=lambda: "2026-11-28T00:00:00Z")


@pytest.fixture()
def a(app, tmp_path):
    cold(app)
    reset_app(app, preset=CW)
    app.session.library.clear()
    sp = app.session_panel
    sp._refresh_library()
    sp.last_comparison = None
    sp.cfg_dir.value = str(tmp_path / "cfg")
    sp.exp_dir.value = str(tmp_path / "exp")
    app.session.directory = tmp_path / "exp"
    sp.cfg_message.value = sp.snap_message.value = sp.cmp_message.value = sp.exp_message.value = ""
    return app


def tagw(a, name):
    w = a.ctrl.widget_by_tag(name)
    assert w is not None, name
    return w


def test_every_widget_of_the_tab_is_tagged(a):
    for t in ("session:cfg-name", "session:cfg-notes", "session:cfg-dir", "session:cfg-save", "session:cfg-file", "session:cfg-load-file", "session:cfg-text", "session:cfg-load-text",
              "session:cfg-message", "session:cfg-link", "session:snap-name", "session:snap-notes", "session:snap-selected", "session:snap-take", "session:snap-a", "session:snap-b",
              "session:snap-compare", "session:snap-restore", "session:snap-remove", "session:snap-list", "session:snap-message", "session:cmp-interp", "session:cmp-trace", "session:cmp-mode",
              "session:cmp-summary", "session:cmp-message", "fig:cmp:image", "fig:cmp:cursor", "session:exp-select", "session:exp-dir", "session:exp-npz", "session:exp-csv", "session:exp-json",
              "session:exp-run", "session:exp-message", "session:exp-links", "session:exp-colab", "plot-text:session.compare", "session:panel", "session:header"):
        tagw(a, t)
    assert a.session_panel.exp_colab.disabled is True                      # not in Colab: the Colab download button is disabled
    assert S.U.check_plot_text(S.SESSION_PLOT_TEXT) == []


def test_save_configuration_writes_the_file_shows_the_json_and_a_download_link(a, tmp_path):
    sp = a.session_panel
    sp.cfg_name.value = "my first config"
    sp.cfg_notes.value = "a note"
    sp.cfg_save.click()
    p = tmp_path / "cfg" / "my_first_config.labconfig.json"
    assert p.is_file()
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["config_hash"] == S.config_hash(a.store.state) and doc["name"] == "my first config" and doc["notes"] == "a note" and doc["label"] == "SYNTHETIC"
    assert json.loads(sp.cfg_text.value) == doc
    m = re.search(r'href="data:application/octet-stream;base64,([^"]+)"', sp.cfg_link.value)
    assert m and base64.b64decode(m.group(1)) == p.read_bytes() and 'download="my_first_config.labconfig.json"' in sp.cfg_link.value
    assert "saved" in plain(sp.cfg_message.value) and S.config_hash(a.store.state)[:16] in plain(sp.cfg_message.value)


def test_load_pasted_json_changes_the_laboratory_and_reports_the_verified_hash(a):
    sp = a.session_panel
    other = L.set_field(a.store.state, "targets[t1].osc_amplitude_m", 0.004)
    sp.cfg_text.value = S.config_to_json(other, name="bigger")
    sp.cfg_load_text.click()
    a.settle()
    assert a.store.state == other and "hashes verified" in plain(sp.cfg_message.value) and S.config_hash(other)[:16] in plain(sp.cfg_message.value)
    assert "bigger" in plain(sp.cfg_message.value) and a.config_hash() == S.config_hash(other)
    assert f"configuration {a.config_hash()[:12]}" in plain(a.summary_html.value)
    b9 = a.ctrl.result("B9")
    assert abs(b9.derived["disp.fit_amplitude_m"].value - 0.004) / 0.004 < 1e-3          # the loaded configuration runs: the displacement fit recovers the loaded amplitude


def test_a_tampered_document_shows_a_refusal_chip_and_changes_nothing(a):
    sp = a.session_panel
    st0 = a.store.state
    doc = json.loads(S.config_to_json(st0))
    doc["state"]["blocks"]["targets"][0]["osc_amplitude_m"] = 0.009
    sp.cfg_text.value = json.dumps(doc)
    sp.cfg_load_text.click()
    assert a.store.state is st0 and "REFUSED" in plain(sp.cfg_message.value) and "block_hashes" in plain(sp.cfg_message.value)
    sp.cfg_text.value = "not json at all"
    sp.cfg_load_text.click()
    assert a.store.state is st0 and "json" in plain(sp.cfg_message.value)
    sp.cfg_file.value = "no_such_file.labconfig.json"
    sp.cfg_load_file.click()
    assert a.store.state is st0 and "path" in plain(sp.cfg_message.value)


def test_save_then_load_from_file_round_trips_the_hashes(a, tmp_path):
    sp = a.session_panel
    h0, st0 = L.block_hashes(a.store.state), a.store.state
    sp.cfg_name.value = "rt"
    sp.cfg_save.click()
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 3.0)
    a.settle()
    assert L.block_hashes(a.store.state) != h0
    sp.cfg_file.value = str(tmp_path / "cfg" / "rt.labconfig.json")
    sp.cfg_load_file.click()
    a.settle()
    assert a.store.state == st0 and L.block_hashes(a.store.state) == h0 and "block(s) changed: B2" in plain(sp.cfg_message.value)


def test_take_snapshots_list_them_and_refuse_duplicates(a):
    sp = a.session_panel
    sp.snap_name.value = "run A"
    sp.snap_notes.value = "baseline"
    sp.snap_take.click()
    assert a.session.library.names() == ("run A",) and "snapshot" in plain(sp.snap_message.value) and "traces" in plain(sp.snap_message.value)
    rows = re.findall(r'<tr data-name="([^"]+)"><td[^>]*><b>[^<]+</b></td><td[^>]*><code>([0-9a-f]{12})</code></td><td[^>]*>(\w+)</td><td[^>]*>(\w+)</td><td[^>]*>(\d+)</td><td[^>]*>(\d+)</td>', sp.snap_list.value)
    exp = a.session.library.get("run A")
    assert rows == [("run A", S.config_hash(a.store.state)[:12], "integrated", "lab_class_example", str(len(exp.traces)), str(len(exp.scalars)))]
    sp.snap_take.click()
    assert "REFUSED" in plain(sp.snap_message.value) and "name" in plain(sp.snap_message.value) and len(a.session.library) == 1
    assert [v for _, v in sp.snap_a.options] == ["run A"]


def test_snapshot_of_only_the_selected_traces(a):
    sp = a.session_panel
    keys = [c.key for c in a.osc.available() if c.domain == "time" and c.y_unit == "V" and c.block in ("B6", "B8")][:2]
    for k in keys:
        a.osc.add(k)
    sp.snap_name.value = "two traces"
    sp.snap_selected.value = True
    sp.snap_take.click()
    assert len(a.session.library.get("two traces").traces) == 2
    sp.snap_selected.value = False


def test_compare_two_snapshots_shows_the_summary_the_trace_chooser_and_the_overlay(a):
    sp = a.session_panel
    a.select_scope("session")                                                # the comparison figure is painted only while the tab is shown
    sp.snap_name.value = "A"
    sp.snap_take.click()
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 2.0)
    a.settle()
    sp.snap_name.value = "B"
    sp.snap_take.click()
    assert sp.snap_a.value in ("A", "B") and sp.snap_b.value in ("A", "B")
    sp.snap_a.value, sp.snap_b.value = "A", "B"
    sp.snap_compare.click()
    cmp = sp.last_comparison
    assert cmp is not None and cmp.a == "A" and cmp.b == "B" and [d.path for d in cmp.param_diff] == ["tx.a_in_v"]
    s = sp.cmp_summary.value
    assert 'data-role="n-params">1<' in s and "tx.a_in_v" in s and "B2" in plain(s) and 'data-name="B2.p_in_w"' in s
    names = [v for _, v in sp.cmp_trace.options]
    assert names == sorted(cmp.traces) and sp.cmp_trace.value in names
    sp.cmp_trace.value = next(n for n in names if n.startswith("B2.b2.") and "after TX" in n)
    spec = sp.cmp_view.spec
    assert [l.label.split(":")[0] for l in spec.lines()] == ["A A", "B B", "B - A"] and sp.cmp_view.png[:8] == b"\x89PNG\r\n\x1a\n"
    ya, yb = spec.lines()[0].values(), spec.lines()[1].values()
    assert np.allclose(yb, 2.0 * ya, rtol=1e-9)                                  # the transmitted amplitude doubled: B = 2 A (closed form)
    assert np.allclose(spec.lines()[2].values(), yb - ya, rtol=1e-12)
    sp.cmp_mode.value = "stack"
    assert len(sp.cmp_view.spec.panels) == 3
    sp.cmp_view.set_cursor(0.5)
    assert len(sp.cmp_view.readout_rows()) == 3


def test_compare_refuses_without_two_experiments_and_restore_and_remove_work(a):
    sp = a.session_panel
    sp.snap_compare.click()
    assert "REFUSED" in plain(sp.cmp_message.value) and sp.last_comparison is None
    sp.snap_name.value = "keep"
    sp.snap_take.click()
    st = a.store.state
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 1.5)
    a.settle()
    sp.snap_a.value = "keep"
    sp.snap_restore.click()
    a.settle()
    assert a.store.state == st and "restored" in plain(sp.snap_message.value)
    sp.snap_remove.click()
    assert len(a.session.library) == 0 and sp.snap_a.value == ""
    sp.snap_restore.click()
    assert "REFUSED" in plain(sp.snap_message.value)


def test_interpolation_checkbox_turns_not_aligned_into_a_labelled_interpolation(a):
    sp = a.session_panel
    sp.snap_name.value = "short"
    sp.snap_take.click()
    a.store.set("record.fs_hz", a.store.state.record.fs_hz * 2.0)
    a.store.set("record.n_samples", a.store.state.record.n_samples * 2)
    a.settle()
    sp.snap_name.value = "long"
    sp.snap_take.click()
    sp.snap_a.value, sp.snap_b.value = "short", "long"
    sp.snap_compare.click()
    assert any(t.status == "NOT_ALIGNED" for t in sp.last_comparison.traces.values())
    sp.cmp_interp.value = True
    assert any(t.status == "interpolated_linear" for t in sp.last_comparison.traces.values())
    assert 'data-status="interpolated_linear"' in sp.cmp_summary.value


def test_export_writes_the_files_and_the_links_are_the_files(a, tmp_path):
    sp = a.session_panel
    sp.exp_run.click()                                                        # the displayed configuration
    out = sp.last_export
    assert set(out) == {"npz", "csv", "json"} and all(p.parent == tmp_path / "exp" and p.is_file() for p in out.values())
    meta, tr, sc = L.load_npz(out["npz"])
    assert meta["label"] == "SYNTHETIC" and meta["certified"] is False and meta["state"] == json.loads(json.dumps(a.store.state.to_dict())) and tr and sc
    links = dict(re.findall(r'data-file="([^"]+)" download="[^"]+" href="data:application/octet-stream;base64,([^"]+)"', sp.exp_links.value))
    big = {p.name for p in out.values() if p.stat().st_size > S.MAX_LINK_BYTES}                  # a COMPLETE export of the scene is large: a file above the limit gets no data-URI link
    assert set(links) == {p.name for p in out.values()} - big
    assert big and all(f"{n} (" in plain(sp.exp_links.value) for n in big) and "too large for an inline link" in plain(sp.exp_links.value)
    for p in out.values():
        if p.name not in big:
            assert base64.b64decode(links[p.name]) == p.read_bytes()
    assert "exported" in plain(sp.exp_message.value)
    sp.exp_npz.value = sp.exp_csv.value = sp.exp_json.value = False
    sp.exp_run.click()
    assert "REFUSED" in plain(sp.exp_message.value) and "formats" in plain(sp.exp_message.value)
    sp.exp_json.value = True
    sp.snap_name.value = "to export"
    sp.snap_take.click()
    sp.exp_select.value = "to export"
    sp.exp_run.click()
    assert list(sp.last_export) == ["json"] and sp.last_export["json"].name == "to_export.json"
    assert json.loads(sp.last_export["json"].read_text(encoding="utf-8"))["metadata"]["name"] == "to export"


def test_the_colab_button_is_a_message_outside_colab(a):
    sp = a.session_panel
    sp.last_export = {}
    assert sp.colab() is False and "export first" in plain(sp.exp_message.value)
