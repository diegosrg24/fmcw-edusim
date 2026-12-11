"""B2a (campaign C, 2026-11-30, R02bV-03): the widget burst of the scope-4 actions in the WHOLE application (lab_app.LabApp, in-process, manual debouncer, pace off so the counters
see messages rather than sleeps). SYNTHETIC.

Contracts: (1) an action leaves NO open widget model that the application root cannot reach (neither one it opened nor one it detached without closing; before B2a every figure
update left its old trace checkboxes behind); (2) the trace checkboxes opened by an action are exactly those of trace names that did not exist before (a redraw with the same names
opens none) and the checkboxes of names that are gone are closed; (3) nothing reachable from the root is ever closed.
Oracles independent of the code under test: Widget.open / _send / close counted at the sender, an independent walk of the models reachable from the root (children + Layout + Style),
and the identity of the checkbox widgets found by that walk before and after the action."""
import collections
import sys

import pytest

from test_lab_app_common import make_app  # noqa: F401  (sets sys.path)
from fmcwsim import lab_ui as U

W = U.W
CHECK_FRAMES = ("_build_checks", "_close_checks", "_sync_checks")


def reach(root) -> dict:
    """{id: model} reachable from `root` (children + Layout + Style), an independent walk."""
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
    return out


def checkboxes(root) -> dict:
    """{id: Checkbox} of the trace-visibility checkboxes displayed under `root` (their lab tag 'fig:<view>:show:<trace>')."""
    return {k: w for k, w in reach(root).items() if isinstance(w, W.Checkbox) and ":show:" in (getattr(w, "_lab_tag", "") or "")}


class Count:
    def __init__(self):
        self.n = collections.Counter()
        self.opened = []

    @staticmethod
    def _checks():
        f = sys._getframe(2)
        while f is not None:
            if f.f_code.co_name in CHECK_FRAMES:
                return True
            f = f.f_back
        return False

    def __enter__(self):
        self._o = (W.Widget.open, W.Widget._send, W.Widget.close)
        o_open, o_send, o_close = self._o
        me = self

        def open_(w, *a, **k):
            me.n["open"] += 1
            me.opened.append(w)
            if me._checks():
                me.n["open_checks"] += 1
            return o_open(w, *a, **k)

        def send_(w, *a, **k):
            me.n["send"] += 1
            return o_send(w, *a, **k)

        def close_(w, *a, **k):
            if getattr(w, "comm", None) is not None:
                me.n["close"] += 1
                if me._checks():
                    me.n["close_checks"] += 1
            return o_close(w, *a, **k)
        W.Widget.open, W.Widget._send, W.Widget.close = open_, send_, close_
        return self

    def __exit__(self, *e):
        W.Widget.open, W.Widget._send, W.Widget.close = self._o
        return False


@pytest.fixture(scope="module")
def app():
    a = make_app(pace=False)
    a.tabs.selected_index = list(a.blocks).index("B4")             # the learner works in scope 4 (its figures are painted)
    a.settle()
    return a


def act(app, fn):
    """Run one action and its deferred work; return (counts, models it left open and unreachable, checkboxes before, checkboxes after). `counts` also holds the number of trace
    names that APPEARED ('names_new') and DISAPPEARED ('names_gone') between consecutive label sets handed to each figure's checkbox builder during the action (the input of the
    builder, recorded here; a figure that is drawn twice in one action with different names - an obsolete result and then the current one - counts both changes)."""
    root = app.widget
    before, cb0 = reach(root), checkboxes(root)
    seq = {}
    orig = U.FigureView._build_checks

    def recorded(view, labels):
        if id(view) not in seq:
            seq[id(view)] = [tuple(cb.description for cb in view.checks_box.children)]
        seq[id(view)].append(tuple(labels))
        return orig(view, labels)
    U.FigureView._build_checks = recorded
    try:
        with Count() as k:
            fn()
            app.settle()
    finally:
        U.FigureView._build_checks = orig
    for sets in seq.values():
        for prev, cur in zip(sets, sets[1:]):
            k.n["names_new"] += len(set(cur) - set(prev))
            k.n["names_gone"] += len(set(prev) - set(cur))
    after, cb1 = reach(root), checkboxes(root)
    left = [w for w in k.opened if getattr(w, "comm", None) is not None and id(w) not in after]
    left += [w for i, w in before.items() if i not in after and getattr(w, "comm", None) is not None]
    assert all(getattr(w, "comm", None) is not None for w in after.values())           # (3) nothing displayed is closed
    return k.n, left, cb0, cb1


def test_add_target_leaves_no_unreachable_model_and_opens_checkboxes_only_for_new_trace_names(app):
    while len(app.store.state.targets.targets) > 1:
        app.targets.remove(app.targets._ids[-1])
        app.settle()
    per_add = []
    for n in range(2, 9):
        k, left, cb0, cb1 = act(app, app.targets.add)
        assert len(app.store.state.targets.targets) == n
        assert left == [], (n, collections.Counter(type(w).__name__ for w in left))      # (1)
        new = [cb for i, cb in cb1.items() if i not in cb0]
        gone = [cb for i, cb in cb0.items() if i not in cb1]
        per_cb = len(reach(new[0])) if new else 3                                     # the models of ONE checkbox (Checkbox + Layout + Style), counted by the walk
        assert per_cb == 3
        assert k["open_checks"] == per_cb * k["names_new"] and k["close_checks"] == per_cb * k["names_gone"], (n, k)     # (2) only for names that appear / disappear
        assert all(cb.comm is None for cb in gone)
        assert len(new) >= 1 and k["names_new"] >= len(new)                           # not vacuous: the geometry / echo figures gain the new target's traces
        per_add.append(k["open"] + k["send"] + k["close"])
    print("B2a burst per add (2 ... 8 targets, whole action):", per_add)


def test_an_edit_that_keeps_the_trace_names_opens_no_checkbox_and_leaves_nothing_behind(app):
    while len(app.store.state.targets.targets) > 1:
        app.targets.remove(app.targets._ids[-1])
        app.settle()
    calls = collections.Counter()
    orig = U.FigureView.set_spec

    def counted(self, *a, **kw):
        calls[self.name] += 1
        return orig(self, *a, **kw)
    U.FigureView.set_spec = counted
    try:
        row = app.targets.row(app.targets._ids[0])["fields"]["range_m"]
        k, left, cb0, cb1 = act(app, lambda: setattr(row.widget, "value", row.to_widget(round(app.store.state.targets.targets[0].range_m + 0.05, 6))))
    finally:
        U.FigureView.set_spec = orig
    assert sum(calls.values()) >= 1, calls                                            # not vacuous: figures were given new data
    assert k["open_checks"] == 0 and k["close_checks"] == 0 and set(cb0) == set(cb1), k
    assert left == [], collections.Counter(type(w).__name__ for w in left)


def test_remove_target_closes_the_gone_traces_checkboxes_and_no_displayed_model(app):
    while len(app.store.state.targets.targets) < 3:
        app.targets.add()
        app.settle()
    k, left, cb0, cb1 = act(app, lambda: app.targets.remove(app.targets._ids[-1]))
    gone = [cb for i, cb in cb0.items() if i not in cb1]
    assert gone and all(cb.comm is None for cb in gone) and left == []
    assert k["open_checks"] == 3 * k["names_new"] and k["close_checks"] == 3 * k["names_gone"], k


def strip(app):
    return (app.summary_html.value, app.change_html.value, app.mode_note.value, app.cost_html.value, tuple(c.value for c in app.chips.values()))


def test_the_status_strip_skips_only_repeated_statuses_and_ends_equal_to_a_fresh_rebuild(app):
    """P4 (lab_app `_status_event`): a status event that repeats the status already shown no longer rebuilds the strip. Oracle: after the action, rebuilding the strip from
    scratch (`refresh_status`, which recomputes every block status) changes NOTHING, and the per-block chips equal the controller's own block_status."""
    while len(app.store.state.targets.targets) > 1:
        app.targets.remove(app.targets._ids[-1])
        app.settle()
    n0 = app.status_refreshes_skipped
    row = app.targets.row(app.targets._ids[0])["fields"]["range_m"]
    for dv in (0.05, -0.05):                                                    # an integrated-chain edit (every 'auto' block recomputes) and back (cache hits)
        row.widget.value = row.to_widget(round(app.store.state.targets.targets[0].range_m + dv, 6))
        app.settle()
        shown = strip(app)
        app.refresh_status()
        assert strip(app) == shown
        for b, chip in app.chips.items():
            assert f'data-status="{app.ctrl.block_status(b)}"' in chip.value, (b, chip.value)
    assert app.status_refreshes_skipped > n0                                     # not vacuous: repeated statuses were seen and skipped
