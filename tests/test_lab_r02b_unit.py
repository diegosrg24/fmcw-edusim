"""R02b (P0, ui-A2b-R02 follow-up): the target editor is RECONCILED, never rebuilt (no kernel, no browser; ipywidgets counted at the sender). SYNTHETIC.

Oracles are independent of the code under test: the number of comm_open of an 'Add target' must equal the number of widget models in the NEW row (counted by walking that row's
own tree); a removal must close exactly the models of the removed row that no displayed container reaches (walked from an explicit root); the identity of every other row's
widgets is unchanged; the state is read through lab_core; the downstream blocks are compared with a fresh lab_chain.ChainRunner run of the same state."""
import collections
import dataclasses
import random
import sys

import pytest

from test_lab_ui_common import make_ctrl  # noqa: F401  (sets sys.path)
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import lab_view_b as V
from test_lab_view_b_common import World

W = U.W
REACTION = ("_on_change", "rebuild", "_build_row", "_dispose", "_sync_orphans", "_update_visibility")      # the editor's reaction to a state change (not the button handler that commits it)


class Count:
    """Counts Widget.open / _send / close (of an open model) while active (the places lab_app.WidgetPacer paces)."""

    def __init__(self, only=None):
        self.n = collections.Counter()
        self.only = only                    # None: every message; a class: only messages sent while a method of an instance of that class is on the stack

    def __enter__(self):
        self._o = (W.Widget.open, W.Widget._send, W.Widget.close)
        o_open, o_send, o_close = self._o
        n, only = self.n, self.only

        def mine():
            if only is None:
                return True
            f = sys._getframe(2)
            while f is not None:
                if isinstance(f.f_locals.get("self"), only) and f.f_code.co_name in REACTION:
                    return True
                f = f.f_back
            return False

        def open_(w, *a, **k):
            if mine():
                n["open"] += 1
            return o_open(w, *a, **k)

        def send_(w, *a, **k):
            if mine():
                n["send"] += 1
            return o_send(w, *a, **k)

        def close_(w, *a, **k):
            if getattr(w, "comm", None) is not None and mine():
                n["close"] += 1
            return o_close(w, *a, **k)
        W.Widget.open, W.Widget._send, W.Widget.close = open_, send_, close_
        return self

    def __exit__(self, *e):
        W.Widget.open, W.Widget._send, W.Widget.close = self._o
        return False


def models(root) -> set:
    """Independent walk (children + layout + style) of the widget models under `root`."""
    out, stack = {}, [root]
    while stack:
        w = stack.pop()
        if id(w) in out:
            continue
        out[id(w)] = w
        for name in ("layout", "style"):
            x = getattr(w, name, None)
            if isinstance(x, W.Widget):
                stack.append(x)
        stack.extend(getattr(w, "children", ()) or ())
    return set(out.values())


def row_widgets(tt, tid):
    r = tt.row(tid)
    return [r["enabled"].widget, r["name"].widget, r["motion"].widget, r["remove"]] + [x.widget for x in r["fields"].values()]


# ---------------------------------------------------------------------------------------------------------------- lab_ui.TargetTable
def test_add_creates_only_the_new_row_and_its_comm_open_equal_the_models_of_that_row():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    for n in range(2, L.MAX_TARGETS + 1):
        before = {tid: (tt.row(tid)["box"], row_widgets(tt, tid)) for tid in tt._ids}
        with Count() as k:
            tt.add_button.click()
        new = tt._ids[-1]
        assert len(tt._ids) == n and tt._ids[:-1] == tuple(before)
        for tid, (box, ws) in before.items():                                # every other row is the SAME object, its widgets the same models, still open
            assert tt.row(tid)["box"] is box and row_widgets(tt, tid) == ws and all(w.comm is not None for w in ws)
        new_models = models(tt.row(new)["box"])
        assert k.n["open"] == len(new_models), (n, k.n, len(new_models))     # comm_open == models of the NEW row only (independent of n)
        assert k.n["close"] == 0
        assert tuple(tt.rows_box.children) == tuple(tt.row(t)["box"] for t in tt._ids)
    assert tt.lifecycle["rows_built"] == L.MAX_TARGETS and tt.lifecycle["rows_closed"] == 0


def test_an_edit_never_rebuilds_a_row_and_sends_no_comm_open():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    tt.add_button.click()
    boxes = {t: tt.row(t)["box"] for t in tt._ids}
    built = tt.lifecycle["rows_built"]
    with Count() as k:
        tt.row("t2")["fields"]["range_m"].widget.value = 3.25                # number
        tt.row("t2")["motion"].widget.value = "constant_velocity"            # dropdown: the motion switch
        tt.row("t1")["name"].widget.value = "renamed"                        # text
        tt.row("t1")["enabled"].widget.value = False                         # checkbox
    assert c.state.targets.by_id("t2").range_m == 3.25 and c.state.targets.by_id("t2").motion == "constant_velocity"
    assert c.state.targets.by_id("t1").name == "renamed" and c.state.targets.by_id("t1").enabled is False
    assert k.n["open"] == 0 and k.n["close"] == 0 and tt.lifecycle["rows_built"] == built
    assert all(tt.row(t)["box"] is b for t, b in boxes.items())
    assert tt.row("t2")["fields"]["velocity_mps"].box.layout.display == "" and tt.row("t2")["fields"]["osc_amplitude_m"].box.layout.display == "none"


def test_remove_detaches_then_closes_exactly_the_models_of_the_removed_row():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    root = W.VBox([tt.widget])                                               # the displayed root
    c._tags["app:root"] = root
    for _ in range(3):
        tt.add_button.click()
    gone = models(tt.row("t3")["box"])
    keep = {t: models(tt.row(t)["box"]) for t in ("t1", "t2", "t4")}
    with Count() as k:
        tt.row("t3")["remove"].click()
    assert tt._ids == ("t1", "t2", "t4")
    assert all(w.comm is None for w in gone)                                 # every model of the removed row is closed ...
    assert k.n["close"] == len(gone) and k.n["open"] == 0                    # ... and nothing else
    assert all(w.comm is not None for ms in keep.values() for w in ms)
    assert not (models(root) & gone)                                         # nothing displayed refers to a closed model
    assert not any(p.startswith("targets[t3]") for p in c.rows) and c.widget_by_tag("target-remove:t3") is None
    assert all(w.comm is not None for w in c._tags.values() if isinstance(w, W.Widget))


def test_a_control_still_displayed_elsewhere_is_never_closed():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    tt.add_button.click()
    shared = tt.row("t2")["fields"]["range_m"]
    other_scope = W.VBox([shared.box])                                       # another scope shows the SAME control row (as scope 3 does)
    root = W.VBox([tt.widget, other_scope])
    c._tags["app:root"] = root
    gone = models(tt.row("t2")["box"])
    tt.remove("t2")
    still = models(shared.box)
    assert all(w.comm is not None for w in still)                            # displayed: kept open
    assert all(w.comm is None for w in gone - still)
    assert tt.lifecycle["widgets_kept_displayed"] == len(still)


def test_without_a_known_displayed_root_a_removed_row_is_detached_but_never_closed():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    tt.add_button.click()
    box = tt.row("t2")["box"]
    gone = models(box)
    holder = W.HBox([tt.row("t2")["fields"]["range_m"].box])                # a container nobody declared (it may be on screen): nothing tells, so nothing is closed
    tt.remove("t2")
    assert box not in tt.rows_box.children and tt._ids == ("t1",)
    assert all(w.comm is not None for w in gone) and tt.lifecycle["rows_detached"] == 1 and tt.lifecycle["rows_closed"] == 0
    holder.close()


def test_close_detached_never_closes_a_model_reachable_from_a_root_random_trees():
    rng = random.Random(20261130)
    for trial in range(40):
        leaves = [W.HTML(value=str(i)) for i in range(12)]
        boxes = []
        for _ in range(6):
            boxes.append(W.HBox(rng.sample(leaves + boxes, k=min(len(leaves + boxes), rng.randint(1, 4)))))
        root = W.VBox(rng.sample(boxes, k=rng.randint(0, 3)))
        cand = rng.sample(boxes, k=rng.randint(1, 4))
        shown_before = models(root)
        cand_models = set().union(*(models(x) for x in cand))
        closed, kept = U.close_detached(cand, (root,))
        assert not (set(closed) & shown_before), trial
        assert all(w.comm is not None for w in shown_before), trial
        assert set(closed) | set(kept) == cand_models and set(kept) == cand_models & shown_before, trial      # everything detached is closed, everything displayed kept
        for w in shown_before:
            w.close()


def test_the_scale_change_replaces_only_rows_whose_controls_differ_and_ids_stay():
    c = make_ctrl(L.default_state("lab_class_example"))
    tt = U.TargetTable(c)
    tt.add_button.click()
    b0 = {t: tt.row(t)["box"] for t in tt._ids}
    tt.rebuild()                                                              # nothing changed: a no-op
    assert {t: tt.row(t)["box"] for t in tt._ids} == b0 and tt.lifecycle["rows_kept"] >= 2
    c.store.replace(L.default_state("scaled_educational"))                   # another scene: rows whose specs differ are rebuilt from the specs of the new state
    want = tt._target_specs(c.state)
    for tid in tt._ids:
        r = tt.row(tid)
        assert U._spec_signature(r["fields"]["range_m"].spec) == U._spec_signature(want[tid]["range_m"])
        assert all(r["fields"][f].widget.value == r["fields"][f].to_widget(L.get_field(c.state, f"targets[{tid}].{f}")) for f in ("range_m", "rcs_m2"))


# ---------------------------------------------------------------------------------------------------------------- lab_view_b.TargetEditor / ScopePanel
@pytest.fixture(scope="module")
def w():
    return World(blocks=("B4", "B5", "B6"))


def test_target_editor_add_remove_is_incremental_and_the_panel_rows_follow(w):
    p4 = w.panels["B4"]
    te = p4.targets
    root = W.VBox([p.widget for p in w.panels.values()])
    w.ctrl._tags["app:root"] = root
    head_box = p4.controls_box.children
    for n in range(2, 6):
        before = {t: te.row(t)["box"] for t in te._ids}
        with Count(only=U.TargetTable) as k:                                       # the editor's own messages (the figures re-draw for any change; not the editor)
            te.add_button.click()
        new = te._ids[-1]
        assert all(te.row(t)["box"] is b for t, b in before.items())
        assert k.n["open"] == len(models(te.row(new)["box"])), (n, k.n)            # comm_open of the editor == the models of the NEW row (independent of n)
        assert set(p4.rows) == set(te.controls()) and all(p4.rows[p] is te.controls()[p] for p in p4.rows)
        assert all(w.ctrl.rows[p] is r for p, r in te.controls().items())          # scope 4 owns the registry of the target fields
    assert p4.controls_box.children == head_box                                    # the heading and the editor box are never re-created
    gone = models(te.row("t3")["box"])
    te.remove("t3")
    assert all(x.comm is None for x in gone) and not (models(root) & gone)
    assert not any(p.startswith("targets[t3]") for p in p4.rows) and "targets[t3].range_m" not in w.ctrl.rows
    w.settle()
    assert w.ctrl.block_status("B4") in ("CURRENT", "STALE") and not w.ctrl.errors          # STALE = a 'run'-class scene waiting for Run (5 targets); the app test below checks CURRENT + the oracle
    te.remove("t1")                                                                    # the row built with the panel: its tags were registered by the panel (target-row:t1, row:...)
    assert all(x.comm is not None for x in w.ctrl._tags.values() if isinstance(x, W.Widget)), "a tag still points to a closed widget"
    for t in list(te._ids)[1:]:
        te.remove(t)
    w.settle()


def test_scope_5_and_6_keep_their_containers_when_nothing_of_theirs_changes(w):
    p5, p6 = w.panels["B5"], w.panels["B6"]
    c5, c6 = tuple(p5.controls_box.children), tuple(p6.controls_box.children)
    with Count() as k:
        p5.rebuild_controls()
        p6.rebuild_controls()
    assert tuple(p5.controls_box.children) == c5 and tuple(p6.controls_box.children) == c6 and k.n["open"] == 0


def test_scope_6_rebuild_closes_only_its_own_detached_containers(w):
    p6 = w.panels["B6"]
    root = W.VBox([p.widget for p in w.panels.values()])
    w.ctrl._tags["app:root"] = root
    old = tuple(p6._own_containers)
    rows = dict(p6.rows)
    p6.rows = {}                                                                     # forces the rebuild path (the containers are rebuilt from the same rows)
    p6.rebuild_controls()
    assert all(x.comm is None for x in old)                                          # the previous containers: detached, then closed
    assert all(r.widget.comm is not None and r.box.comm is not None for r in rows.values())     # the control rows are never closed (they are shown again)
    assert not ({id(x) for x in old} & {id(x) for x in models(root)})
    assert set(p6.rows) == set(rows)


# ---------------------------------------------------------------------------------------------------------------- the application (R02 scenario, in-process)
def test_app_scenario_scopes_4_to_9_equal_a_fresh_chain_run_and_the_registry_stays_scope_4s():
    import hashlib
    import numpy as np
    from fmcwsim import lab_chain as LC
    from test_lab_app_common import make_app
    app = make_app()
    te = app.targets
    for _ in range(7):
        before = {t: te.row(t)["box"] for t in te._ids}
        app.targets.add()
        app.settle()
        assert all(te.row(t)["box"] is b for t, b in before.items())
    app.targets.add()                                                                 # the 9th: a named refusal, nothing changes
    assert len(app.store.state.targets.targets) == L.MAX_TARGETS and "REFUSED" in te.message.value and "targets" in te.message.value
    ids = list(te._ids)
    r = te.row(ids[0])["fields"]["range_m"]
    r.widget.value = r.to_widget(2.5)
    te.row(ids[0])["name"].widget.value = "r02b"
    te.row(ids[1])["motion"].widget.value = "constant_velocity"
    te.row(ids[2])["enabled"].widget.value = False
    te.remove(ids[-1])
    te.remove(ids[-2])
    app.settle()
    app.ctrl.run()                                                                    # the 'run'-class blocks (Run all), as the user would
    app.settle()
    st = app.store.state
    assert [t.id for t in st.targets.targets] == ids[:6] and st.targets.by_id(ids[0]).range_m == 2.5 and st.targets.by_id(ids[1]).motion == "constant_velocity"
    assert all(app.ctrl.rows[p] is row for p, row in te.controls().items())
    for p, row in te.controls().items():                                            # every scope-4 widget shows the state value
        assert row.widget.value == row.to_widget(L.get_field(st, p)), p
    fresh = LC.ChainRunner().run(st, upto="B9", explicit=True, cache=L.ResultCache())

    def hh(b):
        return {k: hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in sorted(b.arrays.items())}
    for B in ("B4", "B5", "B6", "B7", "B8", "B9"):
        assert app.ctrl.block_status(B) == "CURRENT", B
        cur = app.ctrl.result(B)
        assert cur.status == fresh.blocks[B].status and hh(cur) == hh(fresh.blocks[B]), B
