"""H2 (campaign C, 2026-11-30; R02c / F3 residuals): the editor operations OUTSIDE LabApp read the state, build the new one from it and commit it ATOMICALLY
(`lab_core.LabStore.update`), so an edit committed meanwhile by another thread is never undone. SYNTHETIC; values are EXAMPLES. No formal acceptance claim.

Paths (each one before H2 read the state first and `store.replace`d a state built from that read afterwards):
  lab_ui.TargetTable.add / remove / reference, lab_view_b.TargetEditor._operate (add / remove / reference scene), lab_view_a.ScopePanel.load_experiment (the mode it keeps; it holds
  lab_view_a.UI_LOCK, but a store used without LabApp is written by other threads without that lock), lab_ui.LabController._change_scale / _load_preset (the mode they keep).
Inside LabApp the same operations were already serialised by lab_app's UI_LOCK wrappers (R02c; tests/test_lab_r02c_atomic_edit.py) - unchanged.

The interleaving is FORCED (no timing luck), as in tests/test_lab_f3_store_atomic.py: the operation runs on the thread 'h2-held' and is stopped INSIDE its compute step (a wrapper of
the lab_core / lab_compute_b / lab_ui function it calls there waits for an event, on the first selected call of the held thread only), i.e. after its READ of the state and before
its COMMIT; another thread commits an edit meanwhile; then the operation is released.
ORACLE (independent of the code under test): the final LabState equals the state the two changes give in the serial order 'edit, then operation', built here DIRECTLY with
lab_core / lab_compute_b / lab_text_a functions (LabState equality, i.e. every field), and the edited value is checked by value.
NEGATIVE CONTROL: `H2_CODE_ROOT=build_lab/H2/snap/pre` (the package before H2) runs this file alone on the old code: every interleaving test fails (the edit is undone);
evidence build_lab/H2/verify/negctrl_store_update_pre.txt. `WAIT_S` only bounds a join / wait (a deadlock fails the test instead of hanging it); it cures nothing.
"""
import dataclasses
import os
import sys
import threading

import pytest

if os.environ.get("H2_CODE_ROOT"):                      # negative control on a frozen package (the file is then run alone)
    sys.path.insert(0, os.environ["H2_CODE_ROOT"])

pytest.importorskip("ipywidgets")
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as TA  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402

WAIT_S = 30.0
HELD = "h2-held"


def test_the_package_under_test_is_the_intended_one():
    root = os.environ.get("H2_CODE_ROOT")
    if root:
        assert os.path.abspath(L.__file__).startswith(os.path.abspath(root)), L.__file__
    else:
        assert "snap" not in os.path.abspath(L.__file__), L.__file__


def _two_targets(scale="lab_class_example"):
    s = L.default_state(scale)
    s = L.add_target(s, L.TargetSpec(id="t2", name="static", motion="static", range_m=3.0, reflection_mag=0.5, reflection_phase_rad=0.1))
    return dataclasses.replace(s, mode="integrated")


def _ctrl(state):
    return U.LabController(L.LabStore(state), debounce_s=0.0, backend="manual")


def _held(monkeypatch, module, name, when=lambda a, k: True):
    """Wrap `module.name`: its FIRST call on the thread HELD for which `when(args, kwargs)` is true signals `read` after computing its result, then waits for `go`."""
    read, go = threading.Event(), threading.Event()
    orig = getattr(module, name)
    n = {"held": 0}

    def wrapper(*a, **k):
        out = orig(*a, **k)
        if threading.current_thread().name == HELD and when(a, k) and n["held"] == 0:
            n["held"] = 1
            read.set()
            go.wait(WAIT_S)
        return out
    monkeypatch.setattr(module, name, wrapper)
    return read, go


def _run(name, fn):
    box = {}

    def body():
        try:
            box["out"] = fn()
        except BaseException as exc:          # surfaced by the assertions
            box["exc"] = exc
    t = threading.Thread(target=body, name=name, daemon=True)
    t.start()
    return t, box


def _interleave(read, go, held_fn, other_fn, other_committed=None):
    """held_fn on HELD, stopped inside its compute step; other_fn runs meanwhile, to completion, or - when its listeners must wait for a lock the held party holds - until
    `other_committed` (set by a listener that runs FIRST, right after its swap) says its commit is done; then the held party is released."""
    th, hb = _run(HELD, held_fn)
    assert read.wait(WAIT_S), "the operation never reached its hold point (inside its compute step)"
    to, ob = _run("h2-other", other_fn)
    if other_committed is None:
        to.join(WAIT_S)
        assert not to.is_alive(), "the edit waited for the held operation"
    else:
        assert other_committed.wait(WAIT_S), "the edit never committed"
    go.set()
    th.join(WAIT_S); to.join(WAIT_S)
    assert not th.is_alive() and not to.is_alive(), "a party never finished (deadlock)"
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    return hb, ob


# ------------------------------------------------------------------------------------------------ lab_ui.TargetTable (the plain editor)
def test_table_add_keeps_an_edit_committed_while_it_was_being_computed(monkeypatch):
    s0 = _two_targets()
    c = _ctrl(s0)
    tt = U.TargetTable(c)
    path, v = "targets[t1].reflection_mag", 0.61
    assert L.get_field(s0, path) != v
    read, go = _held(monkeypatch, L, "add_target")
    _interleave(read, go, tt.add, lambda: c.store.set(path, v))
    last = s0.targets.targets[-1]                       # the documented rule: a static target 0.5 m beyond the last one, the first free id, name 'target <n>'
    spec = dataclasses.replace(L.TargetSpec(), id="t3", name="target 3", motion="static", range_m=round(last.range_m + 0.5, 6), osc_amplitude_m=0.0)
    want = L.add_target(L.set_field(s0, path, v), spec)
    st = c.store.state
    assert L.get_field(st, path) == v, "the edit was undone by the add"
    assert [t.id for t in st.targets.targets] == ["t1", "t2", "t3"] and st == want
    assert tt.errors == [] and ("target_add", "t3") in c.events


def test_table_remove_keeps_an_edit_committed_while_it_was_being_computed(monkeypatch):
    s0 = _two_targets()
    c = _ctrl(s0)
    tt = U.TargetTable(c)
    path, v = "targets[t1].reflection_mag", 0.62
    read, go = _held(monkeypatch, L, "remove_target")
    _interleave(read, go, lambda: tt.remove("t2"), lambda: c.store.set(path, v))
    st = c.store.state
    assert L.get_field(st, path) == v, "the edit was undone by the remove"
    assert st == L.remove_target(L.set_field(s0, path, v), "t2") and tt.errors == []


def test_table_reference_keeps_an_edit_committed_while_it_was_being_computed(monkeypatch):
    s0 = _two_targets()
    c = _ctrl(s0)
    tt = U.TargetTable(c)
    path, v = "mixer.lo_phase_rad", 0.37
    assert L.get_field(s0, path) != v
    read, go = _held(monkeypatch, L, "set_field", lambda a, k: len(a) >= 2 and a[1] == "targets")
    _interleave(read, go, tt.reference, lambda: c.store.set(path, v))
    st = c.store.state
    assert L.get_field(st, path) == v, "the edit was undone by the reference scene"
    assert st == L.set_field(L.set_field(s0, path, v), "targets", L.default_state(s0.scale).targets.targets) and tt.errors == []


# ------------------------------------------------------------------------------------------------ lab_view_b.TargetEditor (scope 4: compute-layer semantics)
@pytest.mark.parametrize("op,patch,path,v", [
    ("add", "add_target", "targets[t1].reflection_mag", 0.63),
    ("remove", "remove_target", "targets[t1].reflection_mag", 0.64),
    ("reference", "load_reference_scene", "mixer.lo_phase_rad", 0.38),
])
def test_editor_operation_keeps_an_edit_committed_while_it_was_being_computed(monkeypatch, op, patch, path, v):
    s0 = _two_targets()
    c = _ctrl(s0)
    te = VB.TargetEditor(c)
    assert L.get_field(s0, path) != v
    read, go = _held(monkeypatch, VB.CB, patch)
    act = {"add": te.add, "remove": lambda: te.remove("t2"), "reference": te.reference}[op]
    _interleave(read, go, act, lambda: c.store.set(path, v))
    edited = L.set_field(s0, path, v)
    want = {"add": lambda: CB.add_target(edited), "remove": lambda: CB.remove_target(edited, "t2"), "reference": lambda: CB.load_reference_scene(edited)}[op]().state
    st = c.store.state
    assert L.get_field(st, path) == v, f"the edit was undone by the editor's {op}"
    assert st == want and te.errors == []
    reason = c._lab_view_b_reason
    assert reason[0] is st and "REFUSED" not in te.message.value          # the reason the scope panels read names the state actually committed


# ------------------------------------------------------------------------------------------------ lab_view_a.ScopePanel.load_experiment (the mode it keeps)
def test_load_experiment_keeps_a_mode_switch_committed_while_it_was_being_computed(monkeypatch):
    s0 = dataclasses.replace(L.default_state("scaled_educational"), mode="integrated")
    store = L.LabStore(s0)
    committed = threading.Event()
    store.subscribe(lambda ch: committed.set() if threading.current_thread().name == "h2-other" else None)    # FIRST listener: runs right after the edit's swap
    c = U.LabController(store, debounce_s=0.0, backend="manual")
    panel = VA.make_panels(c, blocks=("B1",), lazy=True)["B1"]
    key = TA.EXPERIMENTS[panel.scope_id][0].key
    exp = TA.experiment_state(panel.scope_id, key)
    assert exp.mode != "isolated"                       # non-vacuous: the experiment itself does not carry the switched mode
    read, go = _held(monkeypatch, U, "dataclasses_replace_mode")
    # the mode switch comes from another thread WITHOUT UI_LOCK (a store used outside LabApp); the held load_experiment holds UI_LOCK, so the switch's later listeners (the
    # panel's display updates) wait for it: the switch is awaited up to its commit, not to its end
    _interleave(read, go, lambda: panel.load_experiment(key), lambda: store.set("mode", "isolated"), other_committed=committed)
    st = c.store.state
    assert st.mode == "isolated", "the mode switch was undone by the experiment"
    assert st == dataclasses.replace(exp, mode="isolated")


# ------------------------------------------------------------------------------------------------ lab_ui.LabController: scale chooser and preset loader (the mode they keep)
@pytest.mark.parametrize("which", ["scale", "preset"])
def test_scale_change_and_preset_load_keep_a_mode_switch_committed_meanwhile(monkeypatch, which):
    s0 = dataclasses.replace(L.default_state("lab_class_example"), mode="integrated")
    c = _ctrl(s0)
    name = L.preset_names()[0]
    read, go = _held(monkeypatch, U, "dataclasses_replace_mode")
    act = (lambda: c._change_scale(None, "scaled_educational")) if which == "scale" else (lambda: c._load_preset(name))
    _interleave(read, go, act, lambda: c.store.set("mode", "isolated"))
    base = L.default_state("scaled_educational") if which == "scale" else L.preset_state(name)
    st = c.store.state
    assert st.mode == "isolated", f"the mode switch was undone by the {which} change"
    assert st == dataclasses.replace(base, mode="isolated")


# ------------------------------------------------------------------------------------------------ serial behaviour unchanged
def test_serial_operations_commit_exactly_what_they_did_before():
    """Without concurrency the operations commit the same states as the pre-H2 code computed (read, build, replace): one commit each, paths ('state',)."""
    s0 = _two_targets()
    c = _ctrl(s0)
    tt = U.TargetTable(c)
    seen = []
    c.store.subscribe(lambda ch: seen.append((ch.paths, ch.old, ch.new)))
    tt.add()
    assert len(seen) == 1 and seen[0][0] == ("state",) and seen[0][1] is s0 and [t.id for t in seen[0][2].targets.targets] == ["t1", "t2", "t3"]
    tt.remove("t3")
    assert len(seen) == 2 and seen[1][2] == s0
    tt.reference()
    assert len(seen) == 3 and seen[2][2] == L.set_field(s0, "targets", L.default_state(s0.scale).targets.targets)
