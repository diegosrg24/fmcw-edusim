"""A1b_view -- fix pass round 2, finding ui-A1b-F02 (cost of an edit). On the REAL widgets, kernel side, manual debouncer, in the ASSEMBLED shell (`LabController.scope_tabs` with the panels adopted,
as lab_app builds it: a hidden scope is not repainted).

The cause of the measured seconds: (a) `lab_core.cost_estimate_s` declares the compute only, while an edit also repaints the visible figure twice and the widget callback blocks the kernel for the
first repaint; (b) `ScopePanel.display_results` asked the result cache 35 times per edit and every ask hashes the nine blocks; (c) the review harness measured three scopes repainting because it built the tabs
without binding them to the active blocks (the shell does bind them). What is pinned here: the repaint counts (DETERMINISTIC), the number of cache lookups (DETERMINISTIC), the declared cost against the
closed forms of its definition (DERIVED) and against the measured seconds of the same edit (EMPIRICAL: a bound with a margin, machine dependent). SYNTHETIC."""
import time
from types import SimpleNamespace

import pytest

from test_lab_view_b_common import L, V, World

EDITS = (("B4", "s4.position", "targets[t1].range_m", 1.1), ("B5", "s5.echoes_sum", "rx.lna_gain_db", 27.0), ("B6", "s6.iq_traces", "mixer.iq_gain_error", 0.12),
         ("B6", "s6.iq_plane", "mixer.iq_phase_error_rad", 0.05))


def shell_world(**kw):
    """A World whose scope tabs are bound to the active blocks exactly as the shell does it (`LabController.scope_tabs(..., panels=...)`)."""
    w = World(**kw)
    tabs = w.ctrl.scope_tabs([(V.SCOPE_TITLES[b], p.widget, [b]) for b, p in w.panels.items()], panels=w.panels)
    w.tabs = tabs
    return w


def show(w, block, pid):
    w.tabs.selected_index = list(w.panels).index(block)
    w.panels[block].select_plot(pid)
    w.settle()


def renders(w):
    return {b: sum(v.renders for pp in p.plots.values() for v in pp.views) for b, p in w.panels.items()}


# ============================================================================== (c) repaints: only the visible figure, at most twice
@pytest.mark.parametrize("block, pid, path, value", EDITS)
def test_an_edit_repaints_only_the_visible_figure_of_the_visible_scope_at_most_twice(block, pid, path, value):
    w = shell_world()
    show(w, block, pid)
    r0 = renders(w)
    v = w.panels[block].plots[pid].views[0]
    n0 = v.renders
    w.store.set(path, value)
    w.settle()
    r1 = renders(w)
    assert {b: r1[b] - r0[b] for b in r0 if b != block} == {b: 0 for b in r0 if b != block}          # a hidden scope is never repainted by an edit elsewhere
    assert 1 <= v.renders - n0 <= V.REPAINTS_PER_EDIT                                                   # the STALE watermark while the edit is computed + the new data
    assert r1[block] - r0[block] == v.renders - n0                                                       # ... and no other figure of the scope is painted
    assert w.ctrl.block_status(block) == "CURRENT" and v.painted_overlay is None


# ============================================================================== (b) cache lookups
def test_display_results_asks_the_cache_once_per_configuration_not_once_per_call(monkeypatch):
    w = shell_world()
    show(w, "B6", "s6.iq_traces")
    p = w.panels["B6"]
    calls = []
    real = L.ResultCache.get

    def counting(self, block, state):
        calls.append(block)
        return real(self, block, state)
    monkeypatch.setattr(L.ResultCache, "get", counting)
    p.display_results()
    first = len(calls)
    assert first <= len(L.BLOCKS[:L.BLOCKS.index("B6") + 1]) + 1                                          # one ask per block of the chain (and at most one for the controller's cache)
    for _ in range(6):
        p.display_results()
    assert len(calls) == first                                                                            # the same state and the same cached entries: no further lookup
    asks, evals = [], []
    real_ask, real_eval = p.display_results, p._display_results
    monkeypatch.setattr(p, "display_results", lambda: (asks.append(1), real_ask())[1])
    monkeypatch.setattr(p, "_display_results", lambda *a: (evals.append(1), real_eval(*a))[1])
    w.store.set("mixer.iq_gain_error", 0.11)                                                              # ONE edit: the panel is asked many times by the status hooks, the plots and the tables
    w.settle()
    assert len(asks) >= 8 and 1 <= len(evals) <= 4, (len(asks), len(evals))                              # (before the fix every ask hashed the nine blocks again: 14 evaluations here)
    out = p.display_results()
    assert out["B6"].state_hash == L.block_hash(w.state, "B6") and w.ctrl.block_status("B6") == "CURRENT"   # after the compute the memo does not hold the obsolete answer

def test_the_memoised_answer_equals_the_uncached_one_at_every_step_of_an_edit():
    w = shell_world()
    show(w, "B6", "s6.iq_traces")
    p = w.panels["B6"]

    def same():
        a = p.display_results()
        b = p._display_results(p.state, "B6", L.BLOCKS[:L.BLOCKS.index("B6") + 1])                       # the uncached evaluation
        assert (a is None) == (b is None)
        if a is not None:
            assert set(a) == set(b) and all(a[k] is b[k] for k in a)
    same()
    w.store.set("mixer.iq_gain_error", 0.13)                                                              # obsolete: the last evaluated result is the fallback, flagged STALE by the compute layer
    same()
    assert p.display_results()["B6"].state_hash != L.block_hash(w.state, "B6")
    w.settle()
    same()
    assert p.display_results()["B6"].state_hash == L.block_hash(w.state, "B6")
    w.store.set("rx.lna_gain_db", 27.0)                                                                   # an UPSTREAM edit: every scope is obsolete, then scope 5 alone is computed
    same()
    w.ctrl.run("B5")
    same()
    w.settle()
    same()
    n_chain = len(p.display_results())
    assert n_chain == 6                                                                                   # CURRENT: B1 ... B6 of the shared runner
    w.runner.cache.clear()                                                                                # ONLY the runner's cache is emptied: the answer shrinks to the controller's B6 result
    same()
    assert len(p.display_results()) == 1                                                                  # (a memo that ignored the runner's cached entries would keep the six results)    w.store.set("mixer.iq_gain_error", 0.0)                                                               # back to a configuration whose result is cached (a cache hit, not a new compute)
    w.settle()
    same()
    w.ctrl.cache.clear()                                                                                  # the cache is emptied: the memo must not keep a result the cache no longer holds
    w.runner.cache.clear()
    same()


# ============================================================================== (a) the declared cost
def stub(classes, estimates, delay=0.25, state="S"):
    return SimpleNamespace(state=state, cost_class_fn=lambda b, s: classes[b], cost_estimate_fn=lambda b, s: estimates[b], debouncer=SimpleNamespace(delay_s=delay))


def test_the_declared_cost_follows_its_definition_for_auto_blocks_and_stops_at_the_first_run_block():
    est = {"B4": 0.2, "B5": 0.4, "B6": 0.8}
    c = V.interaction_cost(stub({"B4": "auto", "B5": "auto", "B6": "auto"}, est), "B4")
    cb = V.CALLBACK_OVERHEAD_S + V.RENDER_S_PER_REPAINT
    assert c.cost_class == "auto" and c.recomputed == ("B4", "B5", "B6") and c.repaints == V.REPAINTS_PER_EDIT == 2
    assert c.compute_s == pytest.approx(V.COMPUTE_MARGIN * 0.8, rel=1e-15)                                 # the estimate of the DEEPEST recomputed block (it is cumulative along the chain)
    assert c.callback_s == pytest.approx(cb, rel=1e-15) and c.debounce_s == 0.25
    assert c.idle_s == pytest.approx(cb + 0.25 + V.COMPUTE_MARGIN * 0.8 + V.RENDER_S_PER_REPAINT, rel=1e-15)     # callback + quiet window + compute + the repaint of the new data
    c5 = V.interaction_cost(stub({"B4": "auto", "B5": "run", "B6": "auto"}, est), "B4")                    # B5 waits for Run: the automatic chain stops before it (B6 is not recomputed either)
    assert c5.recomputed == ("B4",) and c5.compute_s == pytest.approx(V.COMPUTE_MARGIN * 0.2, rel=1e-15)
    c6 = V.interaction_cost(stub({"B4": "auto", "B5": "auto", "B6": "auto"}, est), "B6")
    assert c6.recomputed == ("B6",) and c6.compute_s == pytest.approx(V.COMPUTE_MARGIN * 0.8, rel=1e-15)
    r = V.interaction_cost(stub({"B4": "run", "B5": "run", "B6": "run"}, est, delay=0.0), "B5")
    assert r.cost_class == "run" and r.debounce_s == 0.0 and r.idle_s == pytest.approx(V.COMPUTE_MARGIN * 0.4 + V.RENDER_S_PER_REPAINT, rel=1e-15)   # from the press of Run
    assert "nothing is recomputed until Run" in r.text() and "EMPIRICAL" in c.text() and c.label == "SYNTHETIC"
    with pytest.raises(L.LabRefusal) as e:
        V.interaction_cost(stub({}, {}), "B7")
    assert e.value.parameter == "block"


def test_the_declared_cost_of_the_real_controller_uses_lab_cores_class_and_estimate():
    w = shell_world()
    st = w.state
    c = V.interaction_cost(w.ctrl, "B5")
    assert [L.cost_class(b, st) for b in ("B5", "B6")] == ["auto", "auto"] and c.recomputed == ("B5", "B6")
    assert c.compute_s == pytest.approx(V.COMPUTE_MARGIN * L.cost_estimate_s("B6", st), rel=1e-15)
    lab = World("lab_class_example")                                                                       # the laboratory-class scene: its blocks are 'run' blocks (three echoes at 20 090 samples)
    cl = V.interaction_cost(lab.ctrl, "B5")
    assert L.cost_class("B5", lab.state) == "run" and cl.cost_class == "run"
    assert cl.compute_s == pytest.approx(V.COMPUTE_MARGIN * L.cost_estimate_s("B5", lab.state), rel=1e-15)


def test_the_scope_shows_the_declared_cost_and_it_follows_the_configuration():
    w = shell_world()
    show(w, "B6", "s6.iq_traces")
    p = w.panels["B6"]
    t = V._plain(p.status_html.value)
    assert p.interaction == V.interaction_cost(w.ctrl, "B6") and p.interaction.text() in t and "widget callback blocks" in t
    lab = World("lab_class_example")
    tl = V._plain(lab.panels["B5"].status_html.value)
    assert "nothing is recomputed until Run" in tl and lab.panels["B5"].interaction.cost_class == "run"


@pytest.mark.parametrize("block, pid, path, value", EDITS)
def test_the_declared_cost_bounds_the_measured_edit(block, pid, path, value):
    """EMPIRICAL (machine dependent): the declared bound exceeds the seconds of the callback and of the whole edit measured here (one repetition, manual debouncer = no quiet window: the declared
    quiet window is 0 for this controller). The margin of the constants is 1.5 - 3 on the development machine (build_lab/A1b_view/scripts/profile_edit.py)."""
    w = shell_world()
    show(w, block, pid)
    ic = V.interaction_cost(w.ctrl, block)
    assert ic.debounce_s == 0.0
    t0 = time.perf_counter()
    w.store.set(path, value)
    t1 = time.perf_counter()
    w.settle()
    t2 = time.perf_counter()
    assert t1 - t0 <= ic.callback_s, (t1 - t0, ic.callback_s)
    assert t2 - t0 <= ic.idle_s, (t2 - t0, ic.idle_s)
