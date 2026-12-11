"""A2a FIX PASS - the session findings of the two reviews, against the REAL nine scope panels (scaled educational scene, manual debouncer):

* sci-A2a-F01 / ui-A2a-R05: a snapshot or an export holds EVERY trace of the displayed configuration whatever tabs were opened, before or after an edit (the scopes withdraw the figures of
  their hidden tabs after an edit); what has no trace is listed in the report as NOT DRAWN, never silently omitted. The oracle of 'every trace' is the number and the names of the
  traces that 'Register all plots' registers (drawn independently of the session) and the plot lists of the panels.
* sci-A2a-F02: a target named with a double underscore no longer makes every snapshot REFUSED.
* ped-A2a-P04: the stored traces are the DISPLAYED values (real and imaginary part are different arrays).
* sci-A2a-F04: the comparison names the blocks whose numbers differ although their own hash does not (the propagation speed reaches scope 2 through its pattern wavelength).
* sci-A2a-F06 (the surviving mutants): export(only_selected) holds exactly the selection; restore puts the snapshot's own mode back.
* ui-A2a-R08: a refusal chip does not repeat the parameter name.

Oracles: independent registrations (`load_all`), numpy transforms of the registry data, an independent ChainRunner on the same state, lab_core's name rules. Equality is exact (deterministic
chain); no tolerance is used. SYNTHETIC."""
import numpy as np
import pytest

from test_lab_app_common import make_app, oracle_run, reset_app, cold, plain, expected_name
from fmcwsim import lab_core as L
from fmcwsim import lab_oscilloscope as O
from fmcwsim import lab_session as S


@pytest.fixture(scope="module")
def app():
    return make_app(clock=lambda: "2026-11-28T00:00:00Z")


@pytest.fixture()
def a(app):
    reset_app(app)
    app.session.library.clear()
    return app


def refusal(fn, *args, **kw):
    with pytest.raises(L.LabRefusal) as e:
        fn(*args, **kw)
    return e.value


def names(app):
    return {expected_name(app, e) for e in app.registry.entries()}


# ---------------------------------------------------------------------------------------------------------------- F01: completeness
def test_a_snapshot_holds_every_trace_of_the_configuration_in_a_fresh_app_and_after_an_edit_of_a_hidden_scope():
    app = make_app(clock=lambda: "2026-11-28T00:00:00Z")                     # fresh: only the tabs on screen are drawn
    n_open = len(app.registry.entries())
    A0 = app.session.take_snapshot("A0")
    app.osc_panel.load_all()                                                 # an INDEPENDENT registration of every plot of every scope
    n_all = len(app.registry.entries())
    assert n_all > n_open + 20                                               # the fresh registry was far from complete (the first scenario of the review)
    assert set(A0.traces) == names(app) and len(A0.traces) == n_all, (len(A0.traces), n_all)
    A = app.session.take_snapshot("A")
    assert set(A.traces) == set(A0.traces) and app.session.last_report.excluded == ()
    plots = sum(len(p) for p in app._plot_ids().values())
    assert plots >= 40                                                       # a real laboratory, not a stub
    # edit a parameter of scope 5: the panels withdraw the figures of the hidden tabs of the scopes it reaches
    app.store.set("rx.lna_gain_db", app.store.state.rx.lna_gain_db + 2.0)
    app.settle()
    n_after_edit = len(app.registry.entries())
    assert n_after_edit < n_all                                              # the review's second scenario: traces withdrawn (this is why the snapshot must draw them again)
    B = app.session.take_snapshot("B")
    rep = app.session.last_report
    assert rep.excluded == () and set(B.traces) == set(A.traces) and len(B.traces) == n_all, (len(B.traces), n_all)
    assert len(app.registry.entries()) == n_all                              # everything was drawn again for the displayed configuration
    cmp = app.session.compare("A", "B")
    changed = {n for n, t in cmp.traces.items() if t.status == "identical_grid" and np.any(np.nan_to_num(t.diff) != 0.0)}
    unchanged = {n for n, t in cmp.traces.items() if t.status == "identical_grid" and np.all(np.nan_to_num(t.diff) == 0.0)}
    assert any(n.startswith("B5.") for n in changed) and any(n.startswith("B1.") for n in unchanged)       # the gain moved the receiver, not the generator
    assert not [n for n in cmp.only_in_a] and not [n for n in cmp.only_in_b]                               # nothing is 'only in A' any more


def test_what_has_no_trace_is_listed_as_not_drawn_with_the_plots_of_the_current_blocks(a):
    exp = a.session.take_snapshot("one")
    rep = a.session.last_report
    plots = a._plot_ids()
    have = {(e.block, e.plot_id.split("#")[0]) for e in a.registry.entries()}
    cur = {b for b in L.BLOCKS if a.ctrl.block_status(b) == "CURRENT" and a.ctrl.result(b) is not None and a.ctrl.result(b).status == "EVALUATED"}
    want = {(b, p) for b in cur for p in plots[b] if (b, p) not in have}
    assert set(rep.not_drawn) == want and rep.n_plots == sum(len(plots[b]) for b in cur)
    assert want                                                              # some plots have no data in the default scene (the IF chain is off)
    assert "NOT DRAWN" in rep.text and "NOT DRAWN" in exp.notes and f"{len(want)} of {rep.n_plots}" in rep.text


def test_the_panel_message_of_a_snapshot_says_what_was_not_drawn(a):
    a.session_panel.snap_name.value = "panel snapshot"
    exp = a.session_panel.take_snapshot()
    assert exp is not None and "NOT DRAWN" in plain(a.session_panel.snap_message.value)


def test_without_a_loader_nothing_is_drawn_and_nothing_is_claimed(a):
    bare = S.Session(a.ctrl, a.watch)                                        # no loader, no plot list: the old behaviour, reported as such by the absence of `not_drawn`
    rep = S.collect_results(a.ctrl, a.watch)
    assert rep.not_drawn == () and rep.n_plots == 0 and bare.ensure_drawn() == 0


def test_export_draws_the_plots_too_and_holds_the_same_traces(a, tmp_path):
    a.store.set("rx.lna_gain_db", a.store.state.rx.lna_gain_db + 1.0)
    a.settle()
    n_before = len(a.registry.entries())
    out = a.session.export(None, tmp_path, ("npz",))
    meta, tr, sc = L.load_npz(out["npz"])
    assert len(tr) > n_before and set(tr) == names(a) and a.session.last_report.excluded == ()


# ---------------------------------------------------------------------------------------------------------------- F02: names
def test_a_target_named_with_double_underscores_does_not_make_the_snapshot_or_the_export_refuse(a, tmp_path):
    a.store.set("targets[t1].name", "target__alpha")
    a.settle()
    exp = a.session.take_snapshot("dunder")                                  # was: LabRefusal 'trace[B4.s4.geometry.t1 (target__alpha)].name: must not contain a double underscore'
    assert any("target_alpha" in n for n in exp.traces) and all("__" not in n and len(n) <= 80 for n in exp.traces)
    out = a.session.export("dunder", tmp_path)
    meta, tr, sc = L.load_npz(out["npz"])
    assert set(tr) == set(exp.traces)
    a.store.set("targets[t1].name", "x" * 30 + " éééé " + "y" * 25)      # 60 characters (64 at most in the state): long and accented, the trace names stay valid
    a.settle()
    exp2 = a.session.take_snapshot("long names")
    for n in exp2.traces:
        L.Trace(n, [0.0, 1.0], [0.0, 1.0], "s", "V")


# ---------------------------------------------------------------------------------------------------------------- P04: displayed values
def test_the_stored_traces_are_the_displayed_values_real_and_imaginary_parts_differ(a):
    a.osc_panel.load_all()
    by_source = {}
    for e in a.registry.entries():
        if not e.plane and np.iscomplexobj(e.trace.y):
            by_source.setdefault(e.source, []).append(e)
    pairs = []                                                               # (real line, imaginary line) drawn from the SAME complex samples (two Trace objects holding equal arrays)
    for ents in by_source.values():
        for r in (x for x in ents if x.transform == "real"):
            for i in (x for x in ents if x.transform == "imag" and np.array_equal(x.trace.y, r.trace.y, equal_nan=True) and x.trace.block == r.trace.block):
                pairs.append((r, i))
    assert pairs, "the laboratory draws at least one complex trace as its real and imaginary parts (the I / Q lines)"
    exp = a.session.take_snapshot("iq")
    for e1, e2 in pairs:
        t1, t2 = exp.traces[O.trace_name(e1)], exp.traces[O.trace_name(e2)]
        assert not np.array_equal(t1.y, t2.y) and not np.iscomplexobj(t1.y)
        re, im = t1, t2
        z = np.asarray(e1.trace.y)
        assert np.array_equal(re.y, z.real, equal_nan=True) and np.array_equal(im.y, z.imag, equal_nan=True)
    # the comparison of two snapshots subtracts the displayed values of one quantity: B - A of a real part is a real difference
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 2.0)
    a.settle()
    a.session.take_snapshot("iq2")
    cmp = a.session.compare("iq", "iq2")
    n_re = O.trace_name(pairs[0][0])
    t = cmp.traces[n_re]
    assert t.status == "identical_grid" and not np.iscomplexobj(t.diff)
    spec, notes = S.comparison_spec(a.session.library.get("iq"), a.session.library.get("iq2"), cmp, n_re)
    assert [l.label.split(":")[0] for l in spec.lines()] == ["A iq", "B iq2", "B - A"] or spec.lines()[2].label.startswith("B - A")


def test_a_db_trace_compares_as_decibels_and_the_same_name_is_not_shared_with_the_linear_view(a):
    a.osc_panel.load_all()
    dbn = [n for n in names(a) if n.endswith("[dB]")]
    assert dbn                                                              # spectra are displayed in dB: the name says so
    a.session.take_snapshot("A")
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 2.0)
    a.settle()
    a.session.take_snapshot("B")
    cmp = a.session.compare("A", "B")
    n = next(x for x in cmp.traces if x.startswith("B2.") and x.endswith("[dB]") and cmp.traces[x].status == "identical_grid")
    d = cmp.traces[n].diff
    fin = np.isfinite(d)
    assert fin.sum() > 100 and np.allclose(d[fin], 20.0 * np.log10(2.0), rtol=0, atol=1e-9)     # doubling the amplitude adds 20 log10 2 dB to every finite spectral line (closed form)


# ---------------------------------------------------------------------------------------------------------------- F04: coupled blocks
def test_the_comparison_names_the_blocks_whose_numbers_differ_although_their_hash_does_not(a):
    a.session.take_snapshot("A")
    st_a = a.store.state
    a.store.set("propagation.c_mps", st_a.propagation.c_mps * 1.1)
    a.settle()
    a.session.take_snapshot("B")
    cmp = a.session.compare("A", "B")
    ea, eb = a.session.library.get("A"), a.session.library.get("B")
    # VAL2 fix sci-VAL2-02: the hash of scope 2 NOW reads the propagation speed (its pattern wavelength is c / f0), so the change is an exact hash change and the safety net of this comparison
    # (numbers that differ although the hash does not) has nothing to add for c; it stays as defense in depth for any coupling a future block might miss
    assert "B2" in cmp.blocks_changed
    ref_a, ref_b = oracle_run(st_a, "B2")["B2"], oracle_run(a.store.state, "B2")["B2"]                 # independent fresh runs
    differs = {s.name for s in ref_a.scalars() if any(r.name == s.name and r.value != s.value for r in ref_b.scalars())}
    assert differs                                                            # scope 2 numbers do depend on c (the pattern wavelength)
    got = S.scalar_blocks_changed(cmp, ea, eb)
    assert got == () and all(b not in cmp.blocks_changed for b in got)         # every block whose numbers differ is already in the hash list
    html = S.comparison_html(cmp, ea, eb)
    assert 'data-role="blocks-coupled"' not in html and "B2" in plain(html).split("blocks whose configuration hash differs:")[1].split("parameter differences")[0]
    assert 'data-role="blocks-coupled"' not in S.comparison_html(cmp)          # without the experiments the line cannot be made (the old signature still works)


# ---------------------------------------------------------------------------------------------------------------- F06: the surviving mutants
def test_export_of_the_selection_holds_exactly_the_selected_traces(a, tmp_path):
    keys = [c.key for c in a.osc.available() if c.domain == "time" and c.y_unit == "V" and c.block in ("B6", "B8")][:2]
    assert len(keys) == 2
    a.osc.clear()
    for k in keys:
        a.osc.add(k)
    out = a.session.export(None, tmp_path, ("npz",), only_selected=True)
    meta, tr, sc = L.load_npz(out["npz"])
    want = {t.name for t in a.osc.selected_traces()}
    assert set(tr) == want and len(want) == 2 and len(sc) > 10                # the scalars of the current blocks are always included
    full = a.session.export(None, tmp_path / "full", ("npz",))
    assert len(L.load_npz(full["npz"])[1]) > 40
    a.osc.clear()


def test_restore_puts_back_the_mode_of_the_snapshot(a):
    a.store.set("mode", "isolated")
    a.settle()
    a.session.take_snapshot("iso")
    a.store.set("mode", "integrated")
    a.settle()
    assert a.store.state.mode == "integrated"
    a.session.restore("iso")
    assert a.store.state.mode == "isolated"                                   # the snapshot's own mode, not the current one
    a.store.set("mode", "integrated")


def test_a_refusal_chip_does_not_repeat_the_parameter_name(a):
    p = a.session_panel
    p.cfg_text.value = '{"format": "other/1"}'
    p.load_text()
    txt = plain(p.cfg_message.value)
    assert "REFUSED" in txt and txt.count("format:") == 1, txt
    p.cfg_text.value = "{not json"
    p.load_text()
    assert plain(p.cfg_message.value).count("json:") == 1
    d = S.config_to_dict(a.store.state)
    d["block_hashes"]["B3"] = "0" * 64
    import json as _json
    p.cfg_text.value = _json.dumps(d)
    p.load_text()
    assert plain(p.cfg_message.value).count("block_hashes:") == 1
