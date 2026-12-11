"""A2a ROUND 6 - the shell after the final-validation (VAL) fix pass of the other layers.

* VAL ped-VAL-02 fitted the generator view window of the DEFAULT scene at construction only; the Reset button and the scale chooser (`lab_ui.LabController._change_scale`) still loaded the
  UNFITTED default (a 2 GHz / 4096-sample window: 2e-4 of a repetition, a one-spike spectrum). The shell now loads the SAME default scene everywhere (`lab_app.fitted_default_state`).
  Oracle: the closed form of the fitted window (exact fractions: f_dev = B / 2, M = ceil(4 f_dev T_rep), two whole repetitions) and `lab_core.default_state` for everything else.
* VAL ui-VAL-F02: the strip's cost note names the whole chain (the budget is PER BLOCK).
* VAL sci-VAL-02 / ui-VAL-F03 consequences for the shell: B2 is a CHANGED block when a target is enabled (no longer 'coupled'), and an unsupported delay model is owned by B3 (pinned in
  test_lab_app_core / fixpass / round2-4); here, the oscilloscope and the experiments follow the same statuses.
Equality of arrays and hashes is exact (deterministic chain); no tolerance is used except where stated. SYNTHETIC."""
import math
from fractions import Fraction

import pytest

from test_lab_app_common import make_app, oracle_run, plain, sha
from fmcwsim import lab_app as A
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_session as S


def closed_form_view(g):
    """The fitted window of a repeating sawtooth in the envelope representation, from the generator's own numbers (independent of lab_compute_a.suggest_view): f_dev = B / 2, one
    repetition holds M = ceil(4 f_dev T_rep) samples, two whole repetitions. Exact fractions avoid the rounding of 4 * 2000 * 0.01225."""
    T_rep = Fraction(str(g.chirp_s)) + Fraction(str(g.idle_s))
    M = math.ceil(4 * Fraction(str(g.bandwidth_hz)) / 2 * T_rep)
    return float(M / T_rep), 2 * M


@pytest.fixture(scope="module")
def app():
    return make_app()


def test_the_view_window_the_app_opens_with_is_the_closed_form_one(app):
    g = app.store.state.generator
    fs, n = closed_form_view(g)
    assert g.spectrum_n_samples == n and g.spectrum_fs_hz == pytest.approx(fs, rel=1e-12)         # rel 1e-12: float64 of M / T_rep against the exact fraction (DERIVED: a few ulp)


def test_reset_returns_to_the_fitted_default_scene_not_to_the_unfitted_one(app):
    st0 = app.store.state
    app.store.set("generator.spectrum_n_samples", 512)
    app.store.set("generator.spectrum_fs_hz", 3.0e4)
    app.store.set("generator.bandwidth_hz", st0.generator.bandwidth_hz * 0.5)
    app.settle()
    assert app.store.state.generator.spectrum_n_samples == 512
    app.reset()
    app.settle()
    st = app.store.state
    fs, n = closed_form_view(L.default_state("scaled_educational").generator)                    # the default scene's own generator (B, T_rep as in the default)
    assert st.generator.spectrum_n_samples == n and st.generator.spectrum_fs_hz == pytest.approx(fs, rel=1e-12)
    assert st == st0                                                                              # the whole state is the one the app opened with (fitted view included)
    unfit = L.default_state("scaled_educational").generator
    assert unfit.spectrum_n_samples != n and unfit.spectrum_fs_hz != st.generator.spectrum_fs_hz   # the two scenes differ in the view fields ...
    hf, hd = L.block_hashes(st), L.block_hashes(L.default_state("scaled_educational"))
    assert {b for b in L.BLOCKS if hf[b] != hd[b]} == {"B1", "B2"}                                 # ... which only the generator (B1) and the transmitter window (B2) read: B3 ... B9 are unchanged


def test_reset_keeps_the_mode_and_the_scale(app):
    app.set_mode("isolated")
    app.reset()
    app.settle()
    assert app.store.state.mode == "isolated" and app.store.state.scale == "scaled_educational"
    app.set_mode("integrated")
    app.settle()


def test_reset_to_a_preset_is_never_refitted(app):
    name = "ref_sawtooth_iq_single_scaled_noif"
    app.reset(name)
    app.settle()
    want = L.preset_state(name).generator
    got = app.store.state.generator
    assert (got.spectrum_fs_hz, got.spectrum_n_samples) == (want.spectrum_fs_hz, want.spectrum_n_samples)
    app.reset()
    app.settle()


def test_the_scale_chooser_loads_the_fitted_default_of_the_new_scale_and_back(app):
    row = app.scale_row
    row.widget.value = "lab_class_example"
    app.settle()
    st = app.store.state
    assert st.scale == "lab_class_example"
    ref = L.default_state("lab_class_example")
    hs, hr = L.block_hashes(st), L.block_hashes(ref)
    assert {b for b in L.BLOCKS if hs[b] != hr[b]} <= {"B1", "B2"}                                 # only the view-window readers may differ from lab_core's own default of that scale
    # the laboratory-class carrier cannot hold two repetitions in memory: lab_compute_a falls back to a 4096-sample snapshot at a 1-2-5 rate (stated by scope 1); never the unfitted rate
    from fmcwsim import lab_compute_a as CA
    want = CA.suggest_view(ref)
    assert st.generator.spectrum_fs_hz == want["generator.spectrum_fs_hz"] and st.generator.spectrum_n_samples == want["generator.spectrum_n_samples"]
    row.widget.value = "scaled_educational"
    app.settle()
    fs, n = closed_form_view(app.store.state.generator)
    assert app.store.state.scale == "scaled_educational" and app.store.state.generator.spectrum_n_samples == n
    assert app.store.state.generator.spectrum_fs_hz == pytest.approx(fs, rel=1e-12)


def test_the_fitted_scene_computes_the_chain_of_an_independent_run_and_blocks_3_to_9_equal_the_unfitted_scene(app):
    """Every block after Reset is bit-identical to an INDEPENDENT run (fresh runner) of the fitted default scene; B3 ... B9 are also bit-identical to lab_core's own unfitted default
    scene (the window is a VIEW of the generator and the transmitter: nothing downstream reads it)."""
    app.reset()
    app.settle()
    app.ctrl.run()
    app.settle()
    ref = oracle_run(A.fitted_default_state("scaled_educational").with_mode(app.store.state.mode))
    unfit = oracle_run(L.default_state("scaled_educational").with_mode(app.store.state.mode))
    for b in L.BLOCKS:
        got = app.ctrl.result(b)
        assert got is not None and set(got.arrays) == set(ref[b].arrays), b
        assert all(sha(got.arrays[k]) == sha(ref[b].arrays[k]) for k in ref[b].arrays), b
        if b not in ("B1", "B2"):
            assert all(sha(got.arrays[k]) == sha(unfit[b].arrays[k]) for k in unfit[b].arrays), b


def test_the_cost_note_of_the_strip_says_the_budget_is_per_block_and_names_the_whole_chain(app):
    app.refresh_status()
    note = plain(app.cost_html.value)
    assert "PER BLOCK" in note and "3-5 s" in note and "EMPIRICAL" in note
    assert f"{L.AUTO_BUDGET_S}" in note


# ---------------------------------------------------------------------------------------------------------------- VAL ped-VAL-01 meets the oscilloscope and the snapshots
PREVIEW_PLOTS = ("s7_response", "s7_phase_delay", "s7_impulse_step")


def _fresh_preview_app():
    a = make_app()
    a.reset()
    a.settle()
    a.ctrl.run()
    a.settle()
    assert a.store.state.if_chain.enabled is False
    return a


def test_the_analytic_if_responses_of_scope_7_are_marked_as_theory_previews_in_the_oscilloscope():
    """With the IF chain disabled the three analytic IF plots of scope 7 are THEORY PREVIEWS (the panel says so). The registry has no such field, so the oscilloscope would list them as
    ordinary CURRENT traces of the 'analog IF' plane and a learner could overlay a filter that is not in the signal path with the ADC samples. Oracle: the panels' own `PlotData.theory_preview`."""
    a = _fresh_preview_app()
    av = {c.key: c for c in a.osc.available()}
    b7 = [c for c in av.values() if c.block == "B7"]
    assert len(b7) == 9 and {c.plot_id.split("#")[0] for c in b7} == set(PREVIEW_PLOTS)
    for c in b7:
        assert c.preview and "NOT the output of the chain" in c.preview and c.status == "CURRENT", c.key               # still CURRENT by construction (no scene-dependent marker), but never unmarked
    assert all(c.preview == "" for c in av.values() if c.block != "B7")
    for pid in PREVIEW_PLOTS:                                                                                   # the panels' own flag is the oracle
        assert a.panels["B7"].slots[pid].plot.theory_preview is True
    key = b7[0].key
    a.osc.add(key)
    spec, notes = a.osc.figure_spec()
    assert spec.panels[0].lines[0].label.endswith(O_PREVIEW_SUFFIX) and any("theory preview" in n and "NOT the output of the chain" in n for n in notes)
    assert a.osc.selected_traces()[0].name.endswith("(theory preview)")
    a.osc_panel.refresh()
    html = a.osc_panel.channels_html.value
    assert 'data-role="preview"' in html and "THEORY PREVIEW" in html
    a.osc_panel.block_dd.value = "B7"
    assert a.osc_panel.trace_dd.options and all("[theory preview]" in lab for lab, _ in a.osc_panel.trace_dd.options)               # the chooser says it before the trace is added
    a.osc_panel.block_dd.value = a.osc_panel.block_dd.options[0][1] if a.osc_panel.block_dd.options[0][1] != "B7" else ""
    a.osc.clear()


O_PREVIEW_SUFFIX = " (theory preview)"


def test_a_snapshot_never_stores_a_theory_preview_under_the_name_of_a_chain_result():
    a = _fresh_preview_app()
    key = next(c.key for c in a.osc.available("B7") if c.plot_id.startswith("s7_response"))
    a.osc.add(key)
    snap_pv = a.session.take_snapshot("preview", only_selected=True)
    names_pv = list(snap_pv.traces)
    assert len(names_pv) == 1 and names_pv[0].endswith("(theory preview)")
    a.osc.clear()
    a.store.set("if_chain.enabled", True)
    a.settle()
    a.ctrl.run()
    a.settle()
    assert a.ctrl.block_status("B7") == "CURRENT"
    assert all(c.preview == "" for c in a.osc.available("B7"))                                       # the chain has a result: the same plots now draw its response
    key2 = next(c.key for c in a.osc.available("B7") if c.plot_id.startswith("s7_response"))
    a.osc.add(key2)
    snap_chain = a.session.take_snapshot("chain", only_selected=True)
    names_chain = list(snap_chain.traces)
    assert len(names_chain) == 1 and "preview" not in names_chain[0]
    assert set(names_pv).isdisjoint(names_chain)                                                     # different names: the comparison lists them as 'only in A / only in B', never subtracts them
    cmp = a.session.compare("preview", "chain")
    assert set(names_pv) <= set(cmp.only_in_a) and set(names_chain) <= set(cmp.only_in_b) and not (set(names_pv) | set(names_chain)) & set(cmp.traces)
    a.osc.clear()
    a.store.set("if_chain.enabled", False)
    a.settle()


def test_the_shell_runner_keeps_the_propagation_keyed_isolated_cache_as_a_defence():
    """VAL sci-VAL-02 removed the ROOT CAUSE of the isolated-mode order dependence (B2 no longer reads the delay model; measured in build_lab/A2a/verify/r6_iso_order.py: a plain
    ChainRunner now equals a fresh runner per block in four request orders for c_mps and for the delay model). The shell keeps its propagation-keyed isolated cache anyway: a propagation
    field that a block reads and its hash does not would bring the pollution back, and the layer costs nothing. This pins the mechanism (the mutant that removed it is otherwise
    equivalent since the VAL pass)."""
    assert isinstance(A.AppChainRunner()._iso, A.PropagationKeyedCache)
    plain = C.ChainRunner()
    assert A.harden_runner(plain) is True and isinstance(plain._iso, A.PropagationKeyedCache) and A.harden_runner(plain) is False       # idempotent
    a = make_app(start=False)
    assert isinstance(a.runner._iso, A.PropagationKeyedCache)


def test_the_default_scene_is_one_scene_for_the_constructor_reset_and_scale():
    a = make_app(start=False)
    b = make_app(start=False, scale="lab_class_example")
    assert a.store.state == A.fitted_default_state("scaled_educational").with_mode(a.store.state.mode)
    assert b.store.state == A.fitted_default_state("lab_class_example").with_mode(b.store.state.mode)
    assert A.fitted_default_state("scaled_educational") != L.default_state("scaled_educational")     # differs in the view fields (and only there: hashes equal, tested above)
