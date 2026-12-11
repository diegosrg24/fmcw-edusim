"""F3 (campaign C): `lab_core.LabStore.set / set_many / reset / update` read the state and commit the change derived from it ATOMICALLY in lab_core itself (no lab_app needed), and
the store's lock is the innermost lock (no deadlock with an outer lock such as lab_view_a.UI_LOCK, whatever the order the callers take it in).

Why: R02c (build_lab/R02c) MEASURED that an edit and an editor operation run on two kernel threads, and fixed the lost update inside lab_app only (UI_LOCK around the read and the
commit). A LabStore used without LabApp (the standalone scope panels, lab_ui.LabController alone) kept the window: `set` computed `set_field(store.state, ...)` and then committed
it, so a commit made by another thread in between was silently erased.

The interleavings are FORCED (no timing luck), as in tests/test_lab_r02c_atomic_edit.py: the first party is held at a chosen point between its READ of the state and its COMMIT
(a wrapper of a lab_core function it calls there waits for an event, only on the first call of the held thread), the second party commits from another thread meanwhile.
ORACLE (independent of the store code): the final LabState equals the state that the two changes give when applied one after the other (`set_field` / `add_target` /
`remove_target` / `default_state` applied directly), compared field by field (LabState equality) and by value.
NEGATIVE CONTROL: `F3_CODE_ROOT=build_lab/F3/snap/pre` (the HEAD package before F3) runs the same file on the old store (the lost updates appear; the file is then run alone).
`WAIT_OTHER_S` only bounds how long the held party waits for the other one to finish; it cures nothing (with F3 the other party never waits for the held one)."""
import dataclasses
import os
import sys
import threading

import pytest

if os.environ.get("F3_CODE_ROOT"):
    sys.path.insert(0, os.environ["F3_CODE_ROOT"])

from fmcwsim import lab_core as L  # noqa: E402

WAIT_OTHER_S = 30.0         # bound of a join (a deadlock or a lost wake-up fails the test instead of hanging it)


def two_targets(mode="integrated"):
    s = L.default_state("lab_class_example")
    s = L.add_target(s, L.TargetSpec(id="t2", name="static", motion="static", range_m=3.0, reflection_mag=0.5, reflection_phase_rad=0.1))
    return dataclasses.replace(s, mode=mode)


def _held(monkeypatch, name):
    """Wrap `L.<name>` so that its FIRST call on the thread named 'f3-held' signals `read` after computing its result and waits for `go` before returning it."""
    read, go = threading.Event(), threading.Event()
    orig = getattr(L, name)
    state = {"n": 0}

    def wrapper(*a, **k):
        out = orig(*a, **k)
        if threading.current_thread().name == "f3-held":
            state["n"] += 1
            if state["n"] == 1:
                read.set()
                go.wait(WAIT_OTHER_S)
        return out
    monkeypatch.setattr(L, name, wrapper)
    return read, go, state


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


def _interleave(monkeypatch, hold_in, held_fn, other_fn, other_reached=None):
    """held_fn runs on 'f3-held' and is stopped in `hold_in`; other_fn runs meanwhile, to completion (or, with `other_reached`, until it sets that event: a party that is
    EXPECTED to block behind the held one); then the held party is released."""
    read, go, count = _held(monkeypatch, hold_in)
    th, hb = _run("f3-held", held_fn)
    assert read.wait(WAIT_OTHER_S), "the held party never reached its hold point"
    to, ob = _run("f3-other", other_fn)
    if other_reached is None:
        to.join(WAIT_OTHER_S)
    else:
        assert other_reached.wait(WAIT_OTHER_S), "the other party never reached its read"
    other_done = not to.is_alive()
    go.set()
    th.join(WAIT_OTHER_S); to.join(WAIT_OTHER_S)
    assert not th.is_alive() and not to.is_alive(), "a party never finished (deadlock)"
    return hb, ob, other_done, count["n"]


def test_an_edit_computed_before_an_add_never_removes_the_added_target(monkeypatch):
    """The R02bV-01 order on a bare store: the EDIT reads the state, the ADD commits (store.replace of add_target(store.state)), then the edit commits."""
    s0 = two_targets()
    store = L.LabStore(s0)
    new_t = L.TargetSpec(id="t3", name="static", motion="static", range_m=4.0)
    hb, ob, other_done, n = _interleave(monkeypatch, "set_field", lambda: store.set("targets[t2].reflection_mag", 0.7),
                                        lambda: store.replace(L.add_target(store.state, new_t)))
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    assert other_done, "the add waited for the held edit"
    want = L.set_field(L.add_target(s0, new_t), "targets[t2].reflection_mag", 0.7)
    assert [t.id for t in store.state.targets.targets] == ["t1", "t2", "t3"], "the added target was erased by an edit computed before it"
    assert store.state == want
    assert hb["out"].new is store.state and hb["out"].old is ob["out"].new         # the edit's StateChange starts from the state it was really applied to


def test_two_edits_of_different_fields_both_survive(monkeypatch):
    s0 = two_targets()
    store = L.LabStore(s0)
    hb, ob, other_done, n = _interleave(monkeypatch, "set_field", lambda: store.set("mixer.lo_phase_rad", 0.25),
                                        lambda: store.set("targets[t1].reflection_mag", 0.6))
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    assert store.state == L.set_field(L.set_field(s0, "targets[t1].reflection_mag", 0.6), "mixer.lo_phase_rad", 0.25)
    assert store.state.mixer.lo_phase_rad == 0.25 and store.state.targets.by_id("t1").reflection_mag == 0.6


def test_set_many_computed_before_an_edit_keeps_the_edit(monkeypatch):
    assert two_targets().mixer.lo_phase_rad != 0.37                     # the concurrent edit really changes the state (the default is 0.3)
    s0 = two_targets()
    store = L.LabStore(s0)
    items = {"targets[t2].range_m": 2.5, "targets[t2].reflection_mag": 0.4}
    hb, ob, other_done, n = _interleave(monkeypatch, "set_fields", lambda: store.set_many(items),
                                        lambda: store.set("mixer.lo_phase_rad", 0.37))
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    assert store.state == L.set_fields(L.set_field(s0, "mixer.lo_phase_rad", 0.37), list(items.items()))


def test_an_edit_committed_while_another_commit_is_in_progress_is_never_erased(monkeypatch):
    """The window INSIDE the commit: the held edit is stopped in `changed_blocks` (called by the commit path: before the swap on HEAD, after it with F3); another edit commits."""
    s0 = two_targets()
    store = L.LabStore(s0)
    hb, ob, other_done, n = _interleave(monkeypatch, "changed_blocks", lambda: store.set("mixer.lo_phase_rad", 0.35),
                                        lambda: store.set("targets[t1].reflection_mag", 0.55))
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    assert store.state == L.set_field(L.set_field(s0, "mixer.lo_phase_rad", 0.35), "targets[t1].reflection_mag", 0.55)


def test_a_reset_keeps_the_mode_and_studied_block_committed_meanwhile(monkeypatch):
    """`reset()` keeps the mode and the studied block: those of the state it is COMMITTED over (a mode switch committed while the reset was being computed is kept)."""
    s0 = L.set_field(two_targets("integrated"), "mixer.lo_phase_rad", 0.2)
    store = L.LabStore(s0)
    hb, ob, other_done, n = _interleave(monkeypatch, "default_state", lambda: store.reset(),
                                        lambda: store.replace(dataclasses.replace(store.state, mode="isolated", active_block="B5")))
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    want = dataclasses.replace(L.default_state("lab_class_example"), mode="isolated", active_block="B5")
    assert store.state == want and store.state.mode == "isolated" and store.state.active_block == "B5"


def test_update_recomputes_on_the_current_state(monkeypatch):
    if not hasattr(L.LabStore, "update"):
        pytest.fail("LabStore.update (read -> compute -> commit as one step) is missing")
    s0 = two_targets()
    store = L.LabStore(s0)
    new_t = L.TargetSpec(id="t3", name="static", motion="static", range_m=4.0)
    calls = []

    def add(st):
        calls.append(st)
        return L.add_target(st, new_t)
    hb, ob, other_done, n = _interleave(monkeypatch, "add_target", lambda: store.update(add),
                                        lambda: store.set("targets[t1].reflection_mag", 0.45))
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    assert store.state == L.add_target(L.set_field(s0, "targets[t1].reflection_mag", 0.45), new_t)
    assert len(calls) == 2 and calls[0] is s0 and calls[1] is ob["out"].new         # computed again on the state the edit committed


def test_an_edit_of_a_target_removed_meanwhile_is_refused_and_never_resurrects_it(monkeypatch):
    """Serial order 'remove t2, then edit t2' refuses the edit; the concurrent order gives the same answer (the removed target never comes back)."""
    s0 = two_targets()
    store = L.LabStore(s0)
    hb, ob, other_done, n = _interleave(monkeypatch, "set_field", lambda: store.set("targets[t2].reflection_mag", 0.9),
                                        lambda: store.replace(L.remove_target(store.state, "t2")))
    assert "exc" not in ob, ob
    assert [t.id for t in store.state.targets.targets] == ["t1"], "the removed target came back"
    assert store.state == L.remove_target(s0, "t2")
    assert isinstance(hb.get("exc"), L.LabRefusal) and "t2" in str(hb["exc"])


def test_the_store_lock_is_innermost_no_deadlock_with_an_outer_lock_in_either_order(monkeypatch):
    """lab_view_a.UI_LOCK stand-in X. Thread A: store.set whose LISTENER takes X (a panel's display update). Thread B: holds X, then store.set (a UI_LOCK-holding callback).
    A held store lock around the listeners would deadlock here (A holds the store lock and waits for X, B holds X and waits for the store lock)."""
    X = threading.RLock()
    store = L.LabStore(two_targets())
    in_listener, b_has_x = threading.Event(), threading.Event()

    def listener(ch):
        if threading.current_thread().name == "f3-A":
            in_listener.set()
            b_has_x.wait(WAIT_OTHER_S)
        with X:
            pass
    store.subscribe(listener)

    def b():
        with X:
            b_has_x.set()
            assert in_listener.wait(WAIT_OTHER_S)
            return store.set("targets[t1].reflection_mag", 0.65)
    ta, ab = _run("f3-A", lambda: store.set("mixer.lo_phase_rad", 0.15))
    assert in_listener.wait(WAIT_OTHER_S)
    tb, bb = _run("f3-B", b)
    tb.join(WAIT_OTHER_S); ta.join(WAIT_OTHER_S)
    assert not ta.is_alive() and not tb.is_alive(), "deadlock between the store lock and an outer lock"
    assert "exc" not in ab and "exc" not in bb, (ab, bb)
    assert store.state.mixer.lo_phase_rad == 0.15 and store.state.targets.by_id("t1").reflection_mag == 0.65


def test_the_lab_app_wrapping_pattern_is_kept_and_does_not_deadlock(monkeypatch):
    """lab_app (R02c) shadows `store._commit`, `set`, `set_many`, `reset` with instance wrappers that take UI_LOCK (re-entrant) first. The same pattern with a stand-in X:
    the wrapped commit is used by every change (lab_app canonicalises there), and an UNWRAPPED `update` from another thread (it reads the state while the wrapped edit is held,
    then meets X in the wrapped commit) neither deadlocks nor erases the edit: its stale read is detected after X is released and it is recomputed."""
    X = threading.RLock()
    s0 = two_targets()
    store = L.LabStore(s0)
    seen = []

    def locked(fn):
        def wrapper(*a, **k):
            with X:
                return fn(*a, **k)
        return wrapper
    commit = store._commit

    def commit_wrapped(new, paths):
        with X:
            seen.append(tuple(paths))
            return commit(new, paths)
    store._commit = commit_wrapped
    for name in ("set", "set_many", "reset"):
        setattr(store, name, locked(getattr(store, name)))
    new_t = L.TargetSpec(id="t3", name="static", motion="static", range_m=4.0)
    computed_on, reached = [], threading.Event()

    def add(st):
        computed_on.append(st)
        reached.set()
        return L.add_target(st, new_t)
    hb, ob, other_done, n = _interleave(monkeypatch, "set_field", lambda: store.set("targets[t2].reflection_mag", 0.7), lambda: store.update(add),
                                        other_reached=reached)
    assert "exc" not in hb and "exc" not in ob, (hb, ob)
    assert not other_done                                # the update met X in the wrapped commit (held by the wrapped edit, as UI_LOCK in lab_app): the caller's order is kept
    assert computed_on[0] is s0 and computed_on[-1] is hb["out"].new          # read before the edit, recomputed on the edit's committed state
    assert seen[0] == ("targets[t2].reflection_mag",) and set(seen) == {("targets[t2].reflection_mag",), ("state",)}       # every commit went through the wrapper
    assert store.state == L.add_target(L.set_field(s0, "targets[t2].reflection_mag", 0.7), new_t)


def test_a_listener_may_commit_again_and_the_store_stays_usable():
    store = L.LabStore(two_targets())
    log = []

    def listener(ch):
        log.append(ch.paths)
        if ch.paths == ("mixer.lo_phase_rad",):
            store.set("targets[t1].reflection_mag", 0.33)          # a dependent field written from inside the notification (re-entrant)
    store.subscribe(listener)
    ch = store.set("mixer.lo_phase_rad", 0.11)
    assert ch.new.mixer.lo_phase_rad == 0.11
    assert store.state.mixer.lo_phase_rad == 0.11 and store.state.targets.by_id("t1").reflection_mag == 0.33
    assert log == [("mixer.lo_phase_rad",), ("targets[t1].reflection_mag",)]
    store.set("targets[t2].reflection_mag", 0.22)                    # the thread's commit bookkeeping was restored
    assert store.state.targets.by_id("t2").reflection_mag == 0.22


def test_a_refused_value_leaves_the_state_and_the_store_untouched():
    s0 = two_targets()
    store = L.LabStore(s0)
    with pytest.raises(L.LabRefusal):
        store.set("targets[t1].reflection_mag", 7.0)
    with pytest.raises(L.LabRefusal):
        store.update(lambda st: L.set_field(st, "targets[t9].range_m", 1.0))
    assert store.state is s0
    assert store.set("mixer.lo_phase_rad", 0.05).old is s0


def test_many_threads_of_increments_lose_nothing():
    """Stress (not a proof; the forced tests above are): 8 threads x 15 commits, each a read-modify-write of a DIFFERENT target field, plus one add per thread via update."""
    s0 = L.default_state("lab_class_example")
    for k in range(2, 9):
        s0 = L.add_target(s0, L.TargetSpec(id=f"t{k}", name="static", motion="static", range_m=1.0 + k))
    store = L.LabStore(s0)
    ids = [t.id for t in s0.targets.targets]
    errs = []
    start = threading.Barrier(len(ids))

    def worker(tid):
        try:
            start.wait(10)
            for i in range(1, 16):
                store.update(lambda st, i=i: L.set_field(st, f"targets[{tid}].reflection_phase_rad", i / 100.0))
        except BaseException as exc:      # surfaced below
            errs.append(exc)
    th = [threading.Thread(target=worker, args=(t,), daemon=True) for t in ids]
    for t in th:
        t.start()
    for t in th:
        t.join(120)
    assert not errs and not any(t.is_alive() for t in th)
    assert all(store.state.targets.by_id(t).reflection_phase_rad == pytest.approx(0.15, abs=0, rel=0) for t in ids)
