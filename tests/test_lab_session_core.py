"""A2a - the session layer (fmcwsim/lab_session.py): configuration documents (save / load round trip with the SAME hashes, tamper refusals with the named parameter), snapshots of the CURRENT
results only, comparison (parameter diff against an independent flattening, closed forms of the changed quantities, NOT_ALIGNED / labelled interpolation), export content (npz / csv /
json read back), download links, the Colab download call with a fake module. The pure functions run without widgets; the model uses the REAL scope panels of the app (CW 0.2 Hz
laboratory preset, 1000 samples: small records). SYNTHETIC. Tolerances: byte / array equality is exact; closed forms (10 log10 ratio, S = B / T_c) 1e-12 relative."""
import base64
import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from test_lab_app_common import make_app, oracle_run, reset_app, cold, sha, plain, rel, expected_name
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_session as S

CW = "ref_cw_iq_single_lab_noif"


@pytest.fixture(scope="module")
def app():
    return make_app(preset=CW, clock=lambda: "2026-11-28T00:00:00Z")


@pytest.fixture()
def a(app):
    cold(app)                                                                # no cache hit from an earlier test: a returned-to configuration would be CURRENT at once
    reset_app(app, preset=CW)
    app.session.library.clear()
    return app


def refusal(fn, *args, **kw):
    with pytest.raises(L.LabRefusal) as e:
        fn(*args, **kw)
    return e.value


def flat(d, prefix=""):
    """Independent flattening of a nested dict / list structure (not lab_core.to_flat)."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            out.update(flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = d
    return out


# ---------------------------------------------------------------------------------------------------------------- configuration documents
@pytest.mark.parametrize("name", ["ref_cw_iq_multi_lab_if", "ref_sawtooth_iq_single_scaled_if", "ref_triangle_real_multi_lab_noif", "ref_sfcw_iq_single_scaled_noif", "edusim_cw_stationary_target"])
def test_a_saved_configuration_loads_with_the_same_state_and_the_same_hashes(name):
    st = L.preset_state(name)
    loaded = S.config_from_json(S.config_to_json(st, name="x", notes="n"))
    assert loaded.state == st and dict(loaded.block_hashes) == L.block_hashes(st) and loaded.config_hash == S.config_hash(st)
    assert (loaded.name, loaded.notes) == ("x", "n")
    for b in L.BLOCKS:
        assert L.block_hash(loaded.state, b) == L.block_hash(st, b)


def test_the_document_is_labelled_deterministic_and_not_certified():
    st = L.default_state("scaled_educational")
    d = S.config_to_dict(st, name="n")
    assert d["label"] == "SYNTHETIC" and d["certified"] is False and d["format"] == S.CONFIG_FORMAT and d["hash_version"] == L.HASH_VERSION
    assert "EXAMPLES or UNKNOWN" in d["validity_note"] and "path" not in d["package"]
    assert S.config_to_json(st, name="n") == S.config_to_json(st, name="n")
    assert json.loads(S.config_to_json(st))["state"] == st.to_dict()


def test_the_configuration_hash_changes_with_mode_scale_and_any_block_parameter():
    st = L.default_state("scaled_educational")
    h = S.config_hash(st)
    assert len(h) == 64 and int(h, 16) >= 0
    assert S.config_hash(st.with_mode("isolated")) != h
    assert S.config_hash(L.default_state("lab_class_example")) != h
    assert S.config_hash(L.set_field(st, "generator.bandwidth_hz", st.generator.bandwidth_hz * 1.1)) != h
    assert S.config_hash(L.set_field(st, "record.fs_hz", st.record.fs_hz)) == h
    assert refusal(S.config_hash, "x").parameter == "state"


def test_tampering_with_the_document_is_refused_with_the_named_parameter():
    st = L.default_state("scaled_educational")
    d = S.config_to_dict(st)
    edit = copy.deepcopy(d)
    edit["state"]["blocks"]["generator"]["bandwidth_hz"] = 4400.0               # a hand edit that keeps the stored hashes
    e = refusal(S.config_from_json, json.dumps(edit))
    assert e.parameter == "block_hashes" and "B1" in str(e) and "edited" in str(e)
    ed2 = copy.deepcopy(d)
    ed2["config_hash"] = "0" * 64
    assert refusal(S.config_from_json, json.dumps(ed2)).parameter == "config_hash"
    for key, val, par in (("format", "other/1", "format"), ("label", "REAL", "label"), ("lab_state_version", "lab-state/1", "lab_state_version"), ("hash_version", "lab-hash/1", "hash_version")):
        bad = copy.deepcopy(d)
        bad[key] = val
        assert refusal(S.config_from_json, json.dumps(bad)).parameter == par
    miss = copy.deepcopy(d)
    del miss["state"]
    assert refusal(S.config_from_json, json.dumps(miss)).parameter == "state"
    unk = copy.deepcopy(d)
    unk["state"]["blocks"]["generator"]["nonsense"] = 1
    assert refusal(S.config_from_json, json.dumps(unk)).parameter.startswith(("blocks", "state", "generator"))
    assert refusal(S.config_from_json, "{not json").parameter == "json"
    assert refusal(S.config_from_json, "[1, 2]").parameter == "json"
    assert refusal(S.config_from_json, None).parameter == "json"
    assert S.config_from_json(S.config_to_json(st).encode("utf-8")).state == st      # bytes are read too


def test_files_round_trip_and_the_stem_is_validated(tmp_path):
    st = L.preset_state(CW)
    p = S.save_config(st, tmp_path / "sub", "my.cfg", name="mine")
    assert p.name == "my.cfg.labconfig.json" and p.is_file()
    loaded = S.load_config(p)
    assert loaded.state == st and loaded.name == "mine"
    for bad in ("", "../x", "a/b", ".hidden", "a..b", "a b"):
        assert refusal(S.save_config, st, tmp_path, bad).parameter == "stem", bad
    assert refusal(S.load_config, tmp_path / "missing.json").parameter == "path"
    assert S.safe_stem("my experiment / 1") == "my_experiment___1" and S.safe_stem("...") == "experiment"


# ---------------------------------------------------------------------------------------------------------------- the model with the REAL panels
def test_save_change_load_reproduces_the_same_hashes_and_the_same_arrays(a, tmp_path):
    st0 = a.store.state
    h0 = L.block_hashes(st0)
    arrays0 = {b: {k: sha(v) for k, v in a.ctrl.result(b).arrays.items()} for b in L.BLOCKS if a.ctrl.result(b) is not None}
    p = a.session.save_config("round", tmp_path, name="round trip")
    a.store.set("tx.a_in_v", st0.tx.a_in_v * 2.0)
    a.settle()
    st1 = a.store.state
    assert L.block_hashes(st1) != h0
    arrays_changed = {k: sha(v) for k, v in a.ctrl.result("B2").arrays.items()}
    assert arrays_changed != arrays0["B2"]
    loaded, ch = a.session.load_config_file(p)
    a.settle()
    assert a.store.state == st0 and L.block_hashes(a.store.state) == h0 and loaded.config_hash == S.config_hash(st0)
    assert set(ch.changed) == {b for b in L.BLOCKS if L.block_hash(st1, b) != L.block_hash(st0, b)} and "B2" in ch.changed
    for b, ah in arrays0.items():
        assert {k: sha(v) for k, v in a.ctrl.result(b).arrays.items()} == ah, b
    ref = oracle_run(st0)                                                # an independent run of the loaded configuration gives the same arrays
    for b in ("B2", "B6", "B9"):
        assert {k: sha(v) for k, v in ref[b].arrays.items()} == arrays0[b], b


def test_loading_a_document_of_another_mode_and_scale_replaces_the_whole_configuration(a):
    doc = S.config_to_json(L.preset_state("ref_sawtooth_iq_single_scaled_noif").with_mode("isolated"), name="saw")
    loaded, ch = a.session.load_config_text(doc)
    assert a.store.state.mode == "isolated" and a.store.state.scale == "scaled_educational" and a.store.state.generator.kind == "sawtooth"
    assert S.config_hash(a.store.state) == loaded.config_hash
    assert "configuration saw loaded" in plain(a.ctrl.message.value)


def test_a_refused_load_leaves_the_laboratory_untouched(a):
    st0 = a.store.state
    bad = json.loads(S.config_to_json(L.default_state("scaled_educational")))
    bad["block_hashes"]["B3"] = "0" * 64
    assert refusal(a.session.load_config_text, json.dumps(bad)).parameter == "block_hashes"
    assert a.store.state is st0


def test_snapshot_holds_current_scalars_and_traces_equal_to_the_independent_run(a):
    exp = a.session.take_snapshot("A", "first")
    rep = a.session.last_report
    assert exp.created == "2026-11-28T00:00:00Z" and exp.state == a.store.state and rep.excluded == () and rep.n_traces == len(exp.traces) and rep.n_scalars == len(exp.scalars)
    ref = oracle_run(a.store.state)
    want = {s.name: s.value for b in ref.values() if b.status == "EVALUATED" for s in b.scalars()}
    got = {n: s.value for n, s in exp.scalars.items()}
    assert set(got) == {S.O._safe_name(n) for n in want} and all(got[S.O._safe_name(n)] == v for n, v in want.items())
    ents = {expected_name(a, e): e for e in a.registry.entries()}
    assert exp.traces and all(n in ents for n in exp.traces)
    for n, t in exp.traces.items():                                              # the snapshot holds what the figure DISPLAYS (the view transform applied; numpy oracle)
        e = ents[n]
        y = np.asarray(e.trace.y)
        with np.errstate(divide="ignore", invalid="ignore"):
            want, unit = {"real": (np.real(y), e.trace.y_unit), "imag": (np.imag(y), e.trace.y_unit), "abs": (np.abs(y), e.trace.y_unit), "db20": (20 * np.log10(np.abs(y)), "dB"),
                          "phase_rad": (np.angle(y), "rad"), "db10": (10 * np.log10(np.abs(y)), "dB"), "phase_deg": (np.degrees(np.angle(y)), "deg")}[e.transform] if not e.plane else (y, e.trace.y_unit)
        assert np.array_equal(t.y, want, equal_nan=True) and np.array_equal(t.x, e.trace.x) and (t.x_unit, t.y_unit) == (e.trace.x_unit, unit), n
    assert any(t.kind == "ground_truth" for t in exp.traces.values())          # the simulated truth keeps its kind (never an estimator input)
    assert "first" in exp.notes and rep.text.split(";")[0] in exp.notes


def test_a_snapshot_never_contains_obsolete_results(a):
    a.session.take_snapshot("fresh")
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 2.0)               # the blocks that depend on the transmit amplitude are STALE now (no settle)
    rep = S.collect_results(a.ctrl, a.watch)
    assert {w for w, _, _ in rep.excluded} == {"block", "trace"}
    stale_blocks = {n for w, n, _ in rep.excluded if w == "block"}
    assert {"B2", "B9"} <= stale_blocks and not (stale_blocks & set(rep.blocks)) and all(it.block in rep.blocks for it in rep.items)
    assert any("STALE" in r or "obsolete" in r or "another configuration" in r for _, _, r in rep.excluded)
    a.settle()
    a.session.ensure_drawn()                                                   # the tabs that were drawn once are flagged STALE by the edit until they are drawn again
    a.session.refresh_figures()
    rep2 = S.collect_results(a.ctrl, a.watch)
    assert rep2.excluded == () and rep2.n_traces > 0 and "B9" in rep2.blocks


def test_a_snapshot_after_an_edit_first_asks_the_hidden_tabs_to_redraw_so_nothing_current_is_left_out(a):
    """The tabs of a lazy scope that were drawn once are flagged STALE by an edit and redrawn only when opened: the snapshot asks for their redraw (the blocks are current)."""
    a._load_all_plots(("B1", "B2", "B3", "B4", "B5", "B6"))
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 1.5)
    a.settle()
    assert any(a.watch.entry_status(e)[0] == "STALE" for e in a.registry.entries())      # the hidden tabs are flagged, not redrawn
    exp = a.session.take_snapshot("after edit")
    rep = a.session.last_report
    assert rep.excluded == () and len(exp.traces) == len(a.registry.entries()) > 0
    assert all(a.watch.entry_status(e)[0] == "CURRENT" for e in a.registry.entries())
    plain_session = S.Session(a.ctrl, a.watch)                                              # without a puller the stale tabs are listed as excluded (never silently dropped)
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 1.1)
    a.settle()
    rep2 = S.collect_results(a.ctrl, a.watch)
    assert plain_session.refresh_figures() == () and all(w in ("trace", "block") for w, _, _ in rep2.excluded)


def test_snapshot_refusals_name_the_parameter(a):
    a.session.take_snapshot("dup")
    assert refusal(a.session.take_snapshot, "dup").parameter == "name"
    assert refusal(a.session.take_snapshot, "  ").parameter == "name"
    a.session.take_snapshot("dup", replace=True)
    a.ctrl.cache.clear()                                                    # nothing current at all
    a.ctrl.registry.clear()
    e = refusal(a.session.take_snapshot, "nothing")
    assert e.parameter == "results" and "nothing CURRENT" in str(e)


def test_only_the_oscilloscope_selection_is_snapshotted_on_request(a):
    keys = [c.key for c in a.osc.available() if c.domain == "time" and c.y_unit == "V" and c.block in ("B6", "B8")][:2]
    assert len(keys) == 2
    for k in keys:
        a.osc.add(k)
    exp = a.session.take_snapshot("sel", only_selected=True)
    assert len(exp.traces) == 2 and all(t.y_unit == "V" for t in exp.traces.values()) and len(exp.scalars) > 10
    assert refusal(S.collect_results, a.ctrl, a.watch, only_selected=True).parameter == "osc"


def test_the_library_is_bounded_and_named():
    lib = S.ExperimentLibrary(max_items=2)
    st = L.default_state("scaled_educational")
    mk = lambda n: L.snapshot(n, st, [L.Scalar("x", 1.0, "V")])
    lib.add(mk("a"))
    lib.add(mk("b"))
    assert lib.names() == ("a", "b") and "a" in lib and len(lib) == 2
    assert refusal(lib.add, mk("c")).parameter == "experiments" and refusal(lib.add, mk("a")).parameter == "name"
    lib.add(mk("a"), replace=True)
    lib.remove("a")
    assert lib.names() == ("b",) and refusal(lib.get, "a").parameter == "experiment" and refusal(lib.remove, "zz").parameter == "experiment"
    lib.clear()
    assert len(lib) == 0


def test_the_comparison_is_the_parameter_diff_and_the_closed_forms(a):
    a.session.take_snapshot("A")
    st_a = a.store.state
    a.store.set("tx.a_in_v", st_a.tx.a_in_v * 2.0)
    a.settle()
    a.session.take_snapshot("B")
    cmp = a.session.compare("A", "B")
    want = {k: (flat(st_a.to_dict()).get(k), flat(a.store.state.to_dict()).get(k)) for k in set(flat(st_a.to_dict())) | set(flat(a.store.state.to_dict()))
            if flat(st_a.to_dict()).get(k) != flat(a.store.state.to_dict()).get(k)}
    assert len(cmp.param_diff) == len(want) == 1
    assert cmp.param_diff[0].path.endswith("tx.a_in_v") and (cmp.param_diff[0].a, cmp.param_diff[0].b) == (st_a.tx.a_in_v, st_a.tx.a_in_v * 2.0)
    assert cmp.blocks_changed == tuple(b for b in L.BLOCKS if L.block_hash(st_a, b) != L.block_hash(a.store.state, b))
    assert "B2" in cmp.blocks_changed and "B9" in cmp.blocks_changed
    sa, sb, d, u = cmp.scalar_diff["B2.p_in_w"]
    assert u == "W" and rel(sb / sa, 4.0) < 1e-12 and rel(d, sb - sa) < 1e-15                 # P = A^2 / (2 R): doubling the amplitude quadruples the power
    assert rel(sa, 1.0 ** 2 / (2 * 50.0)) < 1e-12
    aligned = [n for n, t in cmp.traces.items() if t.status == "identical_grid"]
    assert aligned and all(np.array_equal(cmp.traces[n].diff, cmp.traces[n].y_b - cmp.traces[n].y_a, equal_nan=True) for n in aligned)
    html = S.comparison_html(cmp)
    assert 'data-role="blocks"' in html and "B2" in plain(html) and f'data-role="n-params">{len(cmp.param_diff)}<' in html and "tx.a_in_v" in html
    assert f'data-role="n-traces">{len(cmp.traces)}<' in html


def test_different_sample_grids_are_not_aligned_unless_interpolation_is_requested_and_then_labelled(a):
    a.session.take_snapshot("A")
    a.store.set("record.fs_hz", a.store.state.record.fs_hz * 2.0)
    a.store.set("record.n_samples", a.store.state.record.n_samples * 2)
    a.settle()
    a.session.take_snapshot("B")
    c0 = a.session.compare("A", "B")
    na = [n for n, t in c0.traces.items() if t.status == "NOT_ALIGNED"]
    assert na and all("pass allow_interpolation" in c0.traces[n].note for n in na)
    c1 = a.session.compare("A", "B", allow_interpolation=True)
    ip = [n for n, t in c1.traces.items() if t.status == "interpolated_linear"]
    assert ip
    ea, eb = a.session.library.get("A"), a.session.library.get("B")
    n = ip[0]
    t = c1.traces[n]
    assert np.allclose(t.y_b, np.interp(t.x, eb.traces[n].x, eb.traces[n].y.real), rtol=1e-12, atol=0) or np.iscomplexobj(eb.traces[n].y)
    assert "interpolated linearly" in t.note
    spec, notes = S.comparison_spec(ea, eb, c0, na[0])
    assert len(spec.lines()) == 2 and any("grids differ" in x for x in notes)
    spec1, notes1 = S.comparison_spec(ea, eb, c1, n)
    assert len(spec1.lines()) == 3 and any("interpolated linear" in x for x in notes1)
    assert refusal(S.comparison_spec, ea, eb, c0, "no such trace").parameter == "trace"


def test_comparison_overlay_has_a_b_and_the_difference_in_one_unit(a):
    a.session.take_snapshot("A")
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 2.0)
    a.settle()
    a.session.take_snapshot("B")
    cmp = a.session.compare("A", "B")
    name = next((n for n, t in cmp.traces.items() if n.startswith("B2.b2.") and t.status == "identical_grid" and "after TX" in n and "[dB]" not in n and "spectr" not in n), None)       # a time trace of scope 2: the amplitude is linear in A_in
    assert name is not None, ([(n, t.status) for n, t in cmp.traces.items() if "b2" in n], sorted(a.session.library.get("A").traces)[:5], sorted(a.session.library.get("B").traces)[:5], a.session.last_report.text)
    spec, notes = S.comparison_spec(a.session.library.get("A"), a.session.library.get("B"), cmp, name)
    labs = [l.label for l in spec.lines()]
    assert labs[0].startswith("A A:") and labs[1].startswith("B B:") and labs[2].startswith("B - A:")
    d = spec.lines()[2].values()
    assert np.allclose(d, spec.lines()[1].values() - spec.lines()[0].values(), rtol=1e-12)
    assert len({l.y_unit() for l in spec.lines()}) == 1
    assert U_png(spec)[:8] == b"\x89PNG\r\n\x1a\n"


def U_png(spec):
    from fmcwsim import lab_ui as U
    return U.render_png(spec)


# ---------------------------------------------------------------------------------------------------------------- export
def test_export_writes_npz_csv_json_with_metadata_and_the_arrays_read_back(a, tmp_path):
    a.session.take_snapshot("exp one", "notes here")
    out = a.session.export("exp one", tmp_path)
    assert set(out) == {"npz", "csv", "json"} and all(p.is_file() and p.stem == "exp_one" for p in out.values())
    exp = a.session.library.get("exp one")
    meta, tr, sc = L.load_npz(out["npz"])
    assert meta["label"] == "SYNTHETIC" and meta["certified"] is False and meta["name"] == "exp one" and meta["block_hashes"] == L.block_hashes(exp.state)
    assert meta["state"] == json.loads(json.dumps(exp.state.to_dict())) and "UNKNOWN" in meta["validity_note"] and meta["created"] == "2026-11-28T00:00:00Z"
    assert set(tr) == set(exp.traces) and set(sc) == set(exp.scalars)
    for n, (x, y) in tr.items():
        assert np.array_equal(x, exp.traces[n].x) and np.array_equal(y, exp.traces[n].y, equal_nan=True)
    assert all(sc[n] == exp.scalars[n].value for n in sc)
    j = json.loads(out["json"].read_text(encoding="utf-8"))
    assert j["metadata"]["label"] == "SYNTHETIC" and j["metadata"]["certified"] is False and set(j["data"]) == set(exp.traces) and j["metadata"]["block_hashes"] == meta["block_hashes"]
    first = next(iter(exp.traces))
    yj = j["data"][first]["y"]
    t0 = exp.traces[first]
    if not np.iscomplexobj(t0.y):
        assert np.allclose(np.array([np.nan if v is None else v for v in yj], float), t0.y, equal_nan=True, rtol=1e-15)
    head = out["csv"].read_text(encoding="utf-8").splitlines()[:3]
    assert "label=SYNTHETIC" in head[0] and "certified=False" in head[0] and head[2].startswith("# state_json=")
    rows = sum(1 for _ in open(out["csv"], encoding="utf-8") if not _.startswith("#")) - 1
    assert rows == sum(t.x.size for t in exp.traces.values())


def test_export_of_the_displayed_configuration_needs_no_snapshot_and_checks_its_arguments(a, tmp_path):
    out = a.session.export(None, tmp_path, ("json",))
    assert list(out) == ["json"] and out["json"].name.startswith("export_") and json.loads(out["json"].read_text(encoding="utf-8"))["metadata"]["state"] == a.store.state.to_dict()
    assert refusal(a.session.export, None, tmp_path, ()).parameter == "formats"
    assert refusal(a.session.export, None, tmp_path, ("xlsx",)).parameter == "formats"
    assert refusal(a.session.export, "no such", tmp_path).parameter == "experiment"
    a.session.take_snapshot("s1")
    assert refusal(a.session.export, "s1", tmp_path, ("npz",), stem="../evil").parameter == "stem"


def test_download_links_embed_the_file_and_large_files_are_not_embedded(tmp_path):
    p = tmp_path / "x.json"
    p.write_bytes(b'{"a": 1}')
    html = S.download_link_html(p, "download x")
    m = __import__("re").search(r'href="data:application/octet-stream;base64,([^"]+)"', html)
    assert m and base64.b64decode(m.group(1)) == b'{"a": 1}' and 'download="x.json"' in html and "8 bytes" in html
    big = S.download_link_html(p, max_bytes=3)
    assert "data:" not in big and "too large" in big and str(p) in big


def test_colab_download_is_a_message_outside_colab_and_calls_files_download_inside(tmp_path, monkeypatch):
    ok, msg = S.colab_download(tmp_path / "x")
    assert ok is False and "not running in Google Colab" in msg
    calls = []
    google = types.ModuleType("google")
    colab = types.ModuleType("google.colab")
    files = types.ModuleType("google.colab.files")
    files.download = lambda p: calls.append(p)
    colab.files = files
    google.colab = colab
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.files", files)
    ok, msg = S.colab_download(tmp_path / "x.npz")
    assert ok is True and calls == [str(tmp_path / "x.npz")] and "x.npz" in msg


def test_restore_puts_the_snapshot_configuration_back(a):
    a.session.take_snapshot("keep")
    st = a.store.state
    a.store.set("tx.a_in_v", st.tx.a_in_v * 1.5)
    a.settle()
    ch = a.session.restore("keep")
    a.settle()
    assert a.store.state == st and set(ch.changed) >= {"B2"} and "restored" in plain(a.ctrl.message.value)
    assert refusal(a.session.restore, "nope").parameter == "experiment"


def test_the_session_module_has_no_numerical_engine_code():
    import ast
    src = Path(S.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned = {"fft", "ifft", "lfilter", "filtfilt", "convolve", "correlate", "polyfit", "lstsq", "hilbert", "welch", "stft"}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not (banned & names)
    imports = {a_.name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "") for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a_ in n.names}
    assert "estimators" not in src and "ground_truth(" not in src and "truth_of" not in src


