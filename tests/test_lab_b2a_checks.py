"""B2a (campaign C, 2026-11-30, R02bV-03): the trace-visibility checkboxes of lab_ui.FigureView are REUSED while the trace names do not change, and only the checkboxes of traces that are
gone are closed, after `checks_box` no longer lists them. In-process with the REAL ipywidgets objects. SYNTHETIC.

Oracles independent of the code under test: Widget.open / close counted at the sender (the place lab_app.WidgetPacer paces), an independent walk of the models reachable from a
displayed root (children + Layout + Style), the trace labels written in the test, and the figure's own readout (which traces are drawn)."""
import collections
import sys

from test_lab_ui_common import make_ctrl, make_trace  # noqa: F401  (sets sys.path)
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U

W = U.W


class Count:
    """Widget.open / close (of an open model) while active; `only_checks` keeps only the messages sent while FigureView._build_checks (or its helpers) is on the stack."""

    def __init__(self, only_checks=False):
        self.n = collections.Counter()
        self.only = only_checks

    def _mine(self):
        if not self.only:
            return True
        f = sys._getframe(2)
        while f is not None:
            if f.f_code.co_name in ("_build_checks", "_close_checks", "_sync_checks"):
                return True
            f = f.f_back
        return False

    def __enter__(self):
        self._o = (W.Widget.open, W.Widget._send, W.Widget.close)
        o_open, o_send, o_close = self._o
        me = self

        def open_(w, *a, **k):
            if me._mine():
                me.n["open"] += 1
            return o_open(w, *a, **k)

        def send_(w, *a, **k):
            if me._mine():
                me.n["send"] += 1
            return o_send(w, *a, **k)

        def close_(w, *a, **k):
            if getattr(w, "comm", None) is not None and me._mine():
                me.n["close"] += 1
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


def spec_of(*names, f0=3.0):
    lines = tuple(U.LineSpec(make_trace(n, f=f0 + 2.0 * i)) for i, n in enumerate(names))
    return U.FigureSpec("p", "t", (U.PanelSpec(lines, ylabel="v"),), xlabel="time")


def drawn(v):
    return [r.label for r in v.readout_rows()]


def test_the_same_trace_names_reuse_every_checkbox_and_send_no_widget_message():
    v = U.FigureView(spec_of("a", "b"), name="b2a1")
    cbs = tuple(v.checks_box.children)
    assert [cb.description for cb in cbs] == ["a", "b"] and all(cb.value for cb in cbs)
    for k in range(3):                                                          # new data, same trace names (an edit redraws the figure)
        with Count(only_checks=True) as c:
            v.set_spec(spec_of("a", "b", f0=4.0 + k))
        assert tuple(v.checks_box.children) == cbs and c.n == collections.Counter(), c.n      # the SAME models; not one message (before: 2 x (Checkbox + Layout + Style) opened)
    assert all(cb.comm is not None for cb in cbs)


def test_a_reused_checkbox_keeps_the_visibility_the_learner_chose_and_still_toggles():
    v = U.FigureView(spec_of("a", "b"), name="b2a2")
    v.checks_box.children[1].value = False                                      # the learner hides 'b'
    assert v.hidden == {"b"} and drawn(v) == ["a"]
    v.set_spec(spec_of("a", "b", f0=5.0))
    assert v.hidden == {"b"} and drawn(v) == ["a"] and [cb.value for cb in v.checks_box.children] == [True, False]
    v.checks_box.children[1].value = True                                       # the reused widget still drives the figure
    assert v.hidden == set() and drawn(v) == ["a", "b"]
    v.set_visible("a", False)
    assert drawn(v) == ["b"] and v.checks_box.children[0].value is False


def test_changed_trace_names_reuse_the_kept_close_only_the_gone_and_open_only_the_new():
    c = make_ctrl(L.default_state())
    v = U.FigureView(spec_of("a", "b", "c"), name="b2a3", controller=c)
    root = W.VBox([v.widget])
    old = {cb.description: cb for cb in v.checks_box.children}
    for cb in old.values():                                                     # the tags are registered as an application registers them (LabApp._register_tags)
        c._tags[cb._lab_tag] = cb
    gone = models(old["a"])                                                     # the checkbox of 'a' with its Layout and Style
    assert len(gone) == 3
    listed_at_close = []
    o_close = W.Widget.close

    def close_watch(w, *a, **kw):                                               # the ORDER on the wire: a model may be closed only once no displayed container lists it
        if getattr(w, "comm", None) is not None:
            listed_at_close.append(any(w is x or w in models(x) for x in root.children) or w in v.checks_box.children)
        return o_close(w, *a, **kw)
    W.Widget.close = close_watch
    try:
        with Count() as k:
            v.set_spec(spec_of("b", "c", "d"))
    finally:
        W.Widget.close = o_close
    assert listed_at_close and not any(listed_at_close)                         # every close came after `checks_box` dropped the checkbox
    new = {cb.description: cb for cb in v.checks_box.children}
    assert list(new) == ["b", "c", "d"]
    assert new["b"] is old["b"] and new["c"] is old["c"] and new["d"] not in old.values()
    assert all(w.comm is None for w in gone)                                    # the checkbox of the trace that is gone: closed, with its Layout / Style
    assert k.n["close"] == len(gone) and k.n["open"] == len(models(new["d"]))     # nothing else closed; only the new trace's checkbox opened
    assert not (models(root) & gone)                                            # nothing displayed refers to a closed model
    assert "fig:b2a3:show:a" not in c._tags and c._tags["fig:b2a3:show:b"] is new["b"]
    assert all(w.comm is not None for w in models(root))
    v.set_visible("d", False)
    assert drawn(v) == ["b", "c"]


def test_checkboxes_a_caller_detached_are_reattached_and_follow_the_visibility_in_force():
    """lab_oscilloscope / lab_session empty a view by clearing `checks_box.children` and `hidden`: the next spec with the same names reattaches the same widgets, all ticked."""
    v = U.FigureView(spec_of("a", "b"), name="b2a4")
    cbs = tuple(v.checks_box.children)
    v.set_visible("b", False)
    v.checks_box.children = ()
    v.hidden.clear()
    with Count(only_checks=True) as k:
        v.set_spec(spec_of("a", "b", f0=6.0))
    assert tuple(v.checks_box.children) == cbs and [cb.value for cb in cbs] == [True, True] and drawn(v) == ["a", "b"]
    assert k.n["open"] == 0 and k.n["close"] == 0


def test_a_label_listed_twice_keeps_two_checkboxes_as_before_and_both_are_reused():
    """lab_view_c hands its own label list (not de-duplicated by FigureSpec.labels): one checkbox per ENTRY, as the pre-B2a builder made, each reused at the next call."""
    v = U.FigureView(spec_of("a", "b"), name="b2a6")
    v._build_checks(("a", "a", "b"))
    first = tuple(v.checks_box.children)
    assert [cb.description for cb in first] == ["a", "a", "b"] and len({id(cb) for cb in first}) == 3
    with Count(only_checks=True) as k:
        v._build_checks(("a", "a", "b"))
    assert tuple(v.checks_box.children) == first and k.n["open"] == 0 and k.n["close"] == 0


def test_a_new_order_of_the_same_names_reorders_without_re_creating():
    v = U.FigureView(spec_of("a", "b"), name="b2a5")
    a, b = v.checks_box.children
    with Count(only_checks=True) as k:
        v.set_spec(spec_of("b", "a"))
    assert tuple(v.checks_box.children) == (b, a) and k.n["open"] == 0 and k.n["close"] == 0
