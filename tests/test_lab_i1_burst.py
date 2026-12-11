"""I1 (campaign C, 2026-11-30), the scope 1-3 share of the 'Add target' widget burst (build_lab/R02, R02b DECISIONS_PENDING row 2): when a target is added or removed, scopes 2 / 3 build
or remove ONLY the group of that target, scope 1 does nothing, no second widget is created for a field scope 4's editor already shows, and no widget is closed while it is displayed.

Kernel-side counter at the sender (where lab_app.WidgetPacer paces): `ipywidgets.Widget.open` (comm_open), `Widget._send` (state / update) and `Widget.close` of an open model (comm_close),
attributed to lab_view_a's control-building code when one of its control functions is on the stack. In-process, REAL ipywidgets objects, manual debouncer (`flush` runs the deferred
work inside the counted window). ORACLES independent of the code under test: the set difference of the widget models reachable from the displayed root before / after the action
(minus the models of scope 4's new row), the LabState, and a reachability check at the moment of every close. SYNTHETIC."""
import sys
from pathlib import Path

import ipywidgets as W
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402

CONTROL_FUNCS = {"_build_controls", "_reconcile_controls", "_deferred_targets", "_build_target_group", "_slot", "_group", "_close_detached", "_forget_target_paths",
                 "rebuild_controls"}


def models(roots):
    """{id: widget} of every widget model reachable from `roots` (children, Layout, Style), by an independent walk."""
    seen, stack = {}, list(roots)
    while stack:
        w = stack.pop()
        if w is None or id(w) in seen or not hasattr(w, "comm"):
            continue
        seen[id(w)] = w
        stack += [getattr(w, "layout", None), getattr(w, "style", None)] + list(getattr(w, "children", ()) or ())
    return seen


class Counter:
    """Counts the widget messages of one action; attribution: the lab_view_a control function on the stack (and its panel's block), else 'other'."""

    def __init__(self, root):
        self.root = root
        self.on = False
        self.n = {}
        self.make_control_from_a = 0
        self.closed_while_displayed = []
        self._orig = (W.Widget.open, W.Widget._send, W.Widget.close, U.LabController.make_control)

    @staticmethod
    def who():
        f = sys._getframe(2)
        while f is not None:
            if f.f_globals.get("__name__", "").endswith("lab_view_a") and f.f_code.co_name in CONTROL_FUNCS:
                slf = f.f_locals.get("self")
                return "A:" + str(getattr(slf, "block", "?"))
            f = f.f_back
        return "other"

    def __enter__(self):
        o_open, o_send, o_close, o_make = self._orig
        cnt = self

        def open_(w, *a, **k):
            if cnt.on:
                key = ("open", cnt.who())
                cnt.n[key] = cnt.n.get(key, 0) + 1
            return o_open(w, *a, **k)

        def send_(w, *a, **k):
            if cnt.on:
                key = ("send", cnt.who())
                cnt.n[key] = cnt.n.get(key, 0) + 1
            return o_send(w, *a, **k)

        def close_(w, *a, **k):
            if cnt.on and getattr(w, "comm", None) is not None:
                key = ("close", cnt.who())
                cnt.n[key] = cnt.n.get(key, 0) + 1
                if id(w) in models([cnt.root]):
                    cnt.closed_while_displayed.append(w)
            return o_close(w, *a, **k)

        def make_(c, *a, **k):
            if cnt.on and cnt.who().startswith("A:"):
                cnt.make_control_from_a += 1
            return o_make(c, *a, **k)
        W.Widget.open, W.Widget._send, W.Widget.close, U.LabController.make_control = open_, send_, close_, make_
        return self

    def __exit__(self, *exc):
        W.Widget.open, W.Widget._send, W.Widget.close, U.LabController.make_control = self._orig
        return False

    def measure(self, fn, flush):
        self.n = {}
        self.on = True
        try:
            fn()
            flush()
        finally:
            self.on = False
        return dict(self.n)


def total(n, who=None, kinds=("open", "send", "close")):
    return sum(v for (k, w), v in n.items() if k in kinds and (who is None or w == who or (who == "A" and w.startswith("A:"))))


class App:
    """Scopes 1-3 (lab_view_a) and scope 4 (lab_view_b, the target editor) on ONE controller, under ONE displayed root tagged 'app:root' (what LabApp.show displays: the only tree in
    which a close is allowed, lab_ui.display_roots). Built in the LabApp order (scopes 1-3 first)."""

    def __init__(self):
        self.store = L.LabStore(L.default_state("scaled_educational"))
        self.ctrl = U.LabController(self.store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
        runner = C.ChainRunner()
        self.a = VA.make_panels(self.ctrl, runner, lazy=True)
        self.b = VB.make_panels(self.ctrl, runner, lazy=True, blocks=("B4",), include_mode=False)
        self.root = U.tag(W.VBox([p.widget for p in list(self.a.values()) + list(self.b.values())]), "app:root")
        self.ctrl._tags["app:root"] = self.root
        self.ctrl.start()
        self.flush()
        self.ed = self.b["B4"].targets

    def flush(self):
        self.ctrl.debouncer.flush()


@pytest.fixture(scope="module")
def app():
    return App()


def test_add_target_builds_only_the_new_targets_groups_and_shares_scope4s_rows(app):
    a = app
    per_add = []
    with Counter(a.root) as cnt:
        for n in range(2, 9):
            areas = lambda: models([p.controls_box for p in a.a.values()])     # the control areas of scopes 1-3 (the figures are another component: lab_ui.FigureView)
            before = areas()
            ids0 = [t.id for t in a.store.state.targets.targets]
            rec = cnt.measure(a.ed.add, a.flush)
            ids1 = [t.id for t in a.store.state.targets.targets]
            new = [t for t in ids1 if t not in ids0]
            assert len(ids1) == n and len(new) == 1
            tid = new[0]
            after = areas()
            editor_new = models([a.ed._rows[tid]["box"]] if "box" in a.ed._rows[tid] else [r.box for r in a.ed._rows[tid]["fields"].values()])
            expected_a = len(set(after) - set(before) - set(editor_new))
            assert total(rec, "A", ("open",)) == expected_a, (n, rec)                 # every model scopes 1-3 open is a model of the new target's groups, nothing else
            assert total(rec, "A:B1") == 0, (n, rec)                                    # scope 1 shows no target control: an 'Add target' does nothing there
            assert cnt.make_control_from_a == 0                                         # no second widget: the new rows are scope 4's, shared
            for b in ("B2", "B3"):
                assert tid in a.a[b]._tgroups and all(a.a[b].rows[p] is a.ctrl.rows[p] for p in a.a[b]._tgroups[tid]["slots"]), b
            per_add.append(total(rec, "A"))
        assert cnt.closed_while_displayed == []
    assert len(set(per_add)) == 1, per_add                                              # constant: independent of the number of targets (only the new target's groups)
    assert per_add[0] <= 60, per_add                                                    # EMPIRICAL bound recorded by I1 (measured value in build_lab/I1/IMPLEMENTATION_NOTES.md); the pre-I1 code sent 381 + 404 + 164 at 8 targets in the full app
    assert all(p.errors == [] for p in a.a.values()) and a.ctrl.debouncer.errors == []


def test_remove_target_closes_exactly_its_detached_groups_and_never_a_displayed_widget(app):
    a = app
    while len(a.store.state.targets.targets) < 3:                                       # two removals need three targets (the last target cannot be removed: a named refusal)
        a.ed.add()
        a.flush()
    with Counter(a.root) as cnt:
        for _ in range(2):
            tid = a.store.state.targets.targets[-1].id
            mine = []
            for b in ("B2", "B3"):
                tg = a.a[b]._tgroups[tid]
                mine += tg["built"] + [s.box for s in tg["slots"].values()] + ([tg["linked"]] if tg["linked"] is not None else [])
            own = {i for w in mine for i in models_flat(w)}
            rec = cnt.measure(lambda: a.ed.remove(tid), a.flush)
            assert total(rec, "A", ("close",)) == len(own), rec                         # exactly the removed target's own containers (+ Layout / Style), not its rows
            assert total(rec, "A", ("open",)) == 0 and total(rec, "A:B1") == 0
            assert all(getattr(w, "comm", None) is None for w in mine)
            assert all(getattr(w, "comm", None) is not None for w in models([a.root]).values())       # nothing displayed refers to a closed model
            for b in ("B2", "B3"):
                assert tid not in a.a[b]._tgroups and not any(p.startswith(f"targets[{tid}]") for p in a.a[b].rows)
        assert cnt.closed_while_displayed == []


def models_flat(w):
    """The model ids a container owns itself (its Layout / Style), without its children."""
    return {id(x) for x in (w, getattr(w, "layout", None), getattr(w, "style", None)) if x is not None and getattr(x, "comm", None) is not None}


def test_an_edit_rebuilds_nothing(app):
    a = app
    tid = a.store.state.targets.targets[0].id
    row = a.ed._rows[tid]["fields"]["range_m"]
    containers = {b: (p.advanced_acc, tuple(p.controls_box.children), {k: v["box"] for k, v in getattr(p, "_tgroups", {}).items()}) for b, p in a.a.items()}
    with Counter(a.root) as cnt:
        rec = cnt.measure(lambda: setattr(row.widget, "value", row.widget.value * 1.05), a.flush)
        assert total(rec, "A", ("open", "close")) == 0 and cnt.make_control_from_a == 0, rec
    for b, p in a.a.items():
        assert containers[b] == (p.advanced_acc, tuple(p.controls_box.children), {k: v["box"] for k, v in getattr(p, "_tgroups", {}).items()}), b


def test_a_pattern_switch_rebuilds_only_the_target_groups_of_scope_3(app):
    """Scope 3 shows the target angles only with a transmit pattern: its target groups are rebuilt (their control set changed), everything else of scopes 1-3 is kept."""
    a = app
    p3, p2 = a.a["B3"], a.a["B2"]
    keep = (p3.advanced_acc, p3.controls_box.children[1], p2.advanced_acc, tuple(p2._tgroups[k]["box"] for k in p2._tgroups), a.a["B1"].advanced_acc)
    g3 = {k: v["box"] for k, v in p3._tgroups.items()}
    with Counter(a.root) as cnt:
        cnt.measure(lambda: a.store.set("tx.pattern", "circular_aperture"), a.flush)
        assert cnt.closed_while_displayed == [] and cnt.make_control_from_a == 0
    assert keep == (p3.advanced_acc, p3.controls_box.children[1], p2.advanced_acc, tuple(p2._tgroups[k]["box"] for k in p2._tgroups), a.a["B1"].advanced_acc)
    assert all(p3._tgroups[k]["box"] is not g3[k] for k in g3)
    for t in a.store.state.targets.targets:
        assert {f"targets[{t.id}].azimuth_deg", f"targets[{t.id}].elevation_deg"} <= set(p3.rows) and p3.rows[f"targets[{t.id}].azimuth_deg"] is a.ctrl.rows[f"targets[{t.id}].azimuth_deg"]
    a.store.set("tx.pattern", "none")
    a.flush()
    assert all(p.errors == [] for p in a.a.values()) and a.ctrl.debouncer.errors == []
