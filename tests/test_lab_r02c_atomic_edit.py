"""R02c (R02bV-01): an edit of a target row and an editor operation (Add target / Remove) that run on DIFFERENT kernel threads never undo each other.

MEASURED in the real stack (build_lab/R02c, `test_lab_r02c_click_routing.py`): with JupyterLab 4.6 (comms over a kernel subshell) and ipykernel 7.4 the 'Add target' click
runs on the MAIN thread and an edit of a row control on the comm-target SUBSHELL thread. Before R02c both computed their new state from a state read OUTSIDE the lock that
serialises the commits (`LabStore.set` computes `set_field(store.state, ...)` before `_commit`; the editor builds its TargetChange from `controller.state` before its commit):
whichever committed second silently erased the other. R02bV-01's record ('add #6' produced no row t6, the editor still said 't5 added') is exactly that: the delayed second
value update of the slider edit (ipywidgets sends the coalesced update after the first one's idle) was computed on the state before 'add #5' and committed after it, removing
t5; 'add #6' then re-created the id t5.

The interleaving is FORCED (no timing luck): the first party is held between its READ of the state and its COMMIT (a wrapper of the function that computes its new state waits
for an event), the second party runs in another thread meanwhile. Oracle (independent of the code under test): the final state holds BOTH changes (the edited value is the
value set; the target list is the one the operation alone would give). With the R02c fix the second party simply waits for the lock until the first has committed (the bounded
waits below then expire by design); without it, one of the two changes is lost.
NEGATIVE CONTROL: `R02C_CODE_ROOT=<a copy of 86d1da2's package>` runs the same tests on the code before the fix (they fail)."""
import os
import sys
import threading

import pytest

if os.environ.get("R02C_CODE_ROOT"):                     # negative control on a frozen package (the file is then run alone)
    sys.path.insert(0, os.environ["R02C_CODE_ROOT"])

pytest.importorskip("ipywidgets")
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from test_lab_app_common import make_app  # noqa: E402

WAIT_OTHER_S = 3.0          # how long the held party waits for the other one to reach / pass its read; with the fix the other one is BLOCKED on the lock and this expires by design


@pytest.fixture(scope="module")
def app():
    a = make_app()
    a.targets.add()
    a.settle()
    return a


def _base(app):
    """Reset to two targets (t1, t2) with a known reflection_mag of t2."""
    st = app.store.state
    while len(st.targets.targets) > 2:
        app.targets.remove(st.targets.targets[-1].id); app.settle(); st = app.store.state
    if len(st.targets.targets) < 2:
        app.targets.add(); app.settle(); st = app.store.state
    tid = st.targets.targets[-1].id
    app.store.set(f"targets[{tid}].reflection_mag", 0.8)
    app.settle()
    assert not app.targets.errors
    return tid


def _held(monkeypatch, module, name, when):
    """Wrap `module.name` so that the call selected by `when(args)` signals `read` after computing its result and then waits for `go` before returning it."""
    read, go = threading.Event(), threading.Event()
    orig = getattr(module, name)

    def wrapper(*a, **k):
        out = orig(*a, **k)
        if when(a) and threading.current_thread().name == "r02c-held":
            read.set()
            go.wait(30)
        return out
    monkeypatch.setattr(module, name, wrapper)
    return read, go


def _run(name, fn):
    box = {}

    def body():
        try:
            box["out"] = fn()
        except BaseException as exc:          # surfaced by the assertion below
            box["exc"] = exc
    t = threading.Thread(target=body, name=name, daemon=True)
    t.start()
    return t, box


def test_an_edit_computed_before_an_add_never_removes_the_added_target(app, monkeypatch):
    """The R02bV-01 order: the EDIT reads the state, the ADD commits, then the edit commits."""
    tid = _base(app)
    path = f"targets[{tid}].reflection_mag"
    read, go = _held(monkeypatch, L, "set_field", lambda a: len(a) >= 2 and a[1] == path)
    te, eb = _run("r02c-held", lambda: app.store.set(path, 0.7))
    assert read.wait(30), "the edit never computed its state"
    ta, ab = _run("r02c-other", app.targets.add)             # the click handler of 'Add target' (another kernel thread)
    ta.join(WAIT_OTHER_S)                                     # without the fix the add completes here; with it, it waits for the edit's lock
    go.set()
    te.join(60); ta.join(120)
    assert not te.is_alive() and not ta.is_alive()
    assert "exc" not in eb and "exc" not in ab, (eb, ab)
    app.settle()
    st = app.store.state
    ids = [t.id for t in st.targets.targets]
    assert len(ids) == 3, f"the added target was erased by an edit computed before it: {ids}"
    assert st.targets.by_id(tid).reflection_mag == pytest.approx(0.7, abs=0, rel=0)
    assert not app.targets.errors
    assert sorted(app.targets._ids) == sorted(ids), "the editor's rows follow the state"


def test_an_add_computed_before_an_edit_never_reverts_the_edit(app, monkeypatch):
    """The other order: the ADD reads the state and builds its target list, the EDIT commits, then the add commits."""
    tid = _base(app)
    path = f"targets[{tid}].reflection_mag"
    read, go = _held(monkeypatch, CB, "add_target", lambda a: True)
    ta, ab = _run("r02c-held", app.targets.add)
    assert read.wait(30), "the add never computed its change"
    te, eb = _run("r02c-other", lambda: app.store.set(path, 0.6))
    te.join(WAIT_OTHER_S)
    go.set()
    ta.join(120); te.join(60)
    assert not te.is_alive() and not ta.is_alive()
    assert "exc" not in eb and "exc" not in ab, (eb, ab)
    app.settle()
    st = app.store.state
    assert len(st.targets.targets) == 3
    assert st.targets.by_id(tid).reflection_mag == pytest.approx(0.6, abs=0, rel=0), "the edit was reverted by an add computed before it"
    assert not app.targets.errors


def test_a_remove_and_an_edit_of_another_row_both_survive(app, monkeypatch):
    """Remove (scheduled on the subshell thread in the real stack) against an edit of another row on the main thread: both changes survive."""
    tid = _base(app)
    app.targets.add(); app.settle()
    victim = app.store.state.targets.targets[-1].id
    path = f"targets[{tid}].reflection_mag"
    read, go = _held(monkeypatch, L, "set_field", lambda a: len(a) >= 2 and a[1] == path)
    te, eb = _run("r02c-held", lambda: app.store.set(path, 0.5))
    assert read.wait(30)
    tr, rb = _run("r02c-other", lambda: app.targets.remove(victim))
    tr.join(WAIT_OTHER_S)
    go.set()
    te.join(60); tr.join(120)
    assert "exc" not in eb and "exc" not in rb, (eb, rb)
    app.settle()
    st = app.store.state
    assert victim not in [t.id for t in st.targets.targets], "the removed target came back"
    assert st.targets.by_id(tid).reflection_mag == pytest.approx(0.5, abs=0, rel=0)
