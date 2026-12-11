"""R02 - the target lifecycle and the bounded widget traffic of a user action (in-process; no kernel, no browser). SYNTHETIC.

Review ui-A2b-R02 (intermittent 'widget model not found' after 'Add target'): the cause is a BURST of widget messages (2 900 for the second target up to 5 100 for the eighth, MEASURED in
`build_lab/R02/scripts/count_burst.py`) that the Jupyter server cannot drain; ZeroMQ drops single messages (the kernel sent them, the page never got them). `LabApp._action_paced` bounds the
traffic of every state commit / deferred recomputation / Run like the build's own pacer. These tests pin the CONTRACT of that bound (class attributes restored, re-entrant, thread-safe, never
doubled, exact pause count) and the lifecycle semantics of the target editor on the success AND the failure paths. The kernel-side and the real-browser evidence are in
`test_lab_r02_kernel.py` / `test_lab_r02_browser.py`. Oracles: closed forms (message counts), `lab_core` / an INDEPENDENT fresh `ChainRunner` (`oracle_run`), `ipywidgets` class attributes."""
import sys
import threading
from pathlib import Path

import ipywidgets as W
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_lab_app_common import block_array_hashes, make_app, oracle_run  # noqa: E402
from fmcwsim import lab_app as A  # noqa: E402
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

ATTRS = ("open", "_send")


def class_attrs():
    return {n: getattr(W.Widget, n) for n in ATTRS}


@pytest.fixture()
def small(monkeypatch):
    """A two-block app with a pace (the kernel is simulated: the pace is given explicitly) and a sleep that does nothing, so that the number of pauses is exact."""
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    return A.LabApp(blocks=("B1", "B4"), backend="manual", debounce_s=0.0, pace=(8, 0.02))


# ---------------------------------------------------------------------------------------------------------------- the pacing context
def test_an_app_without_a_pace_has_no_action_pacer_and_the_context_changes_nothing():
    plain = A.LabApp(blocks=("B1",), backend="manual", debounce_s=0.0)                 # in-process, no kernel: automatic = no pacing
    assert plain.pace is None and plain.action_pacer is None
    before = class_attrs()
    with plain._action_paced():
        assert class_attrs() == before
    assert class_attrs() == before


def test_the_context_patches_the_widget_class_while_open_and_restores_it_when_the_last_user_leaves(small):
    before = class_attrs()
    assert small.action_pacer is not None and small.action_pacer is not small.pacer
    with small._action_paced():
        inside = class_attrs()
        assert all(inside[n] is not before[n] and getattr(inside[n], "_fmcw_paced", False) for n in ATTRS)
        with small._action_paced():                                                    # re-entrant: a commit that schedules a recomputation, a Run that commits
            assert class_attrs() == inside                                             # the SAME wrappers (never patched twice)
        assert class_attrs() == inside                                                 # the inner exit does not restore: the outer user is still inside
    assert class_attrs() == before and small._action_depth == 0 and not small._action_entered


def test_the_context_restores_the_class_when_the_body_raises(small):
    before = class_attrs()
    with pytest.raises(RuntimeError):
        with small._action_paced():
            raise RuntimeError("boom")
    assert class_attrs() == before and small._action_depth == 0


def test_the_pause_count_is_exactly_the_number_of_messages_over_the_batch(small):
    """Closed form: the pacer sleeps after every `batch` = 8 messages, so K messages cost floor(K / 8) pauses (the counter carries over between contexts)."""
    n0 = small.action_pacer.pauses
    k = 0
    with small._action_paced():
        for i in range(37):                                                            # 37 new widgets: one comm_open each; their layout / style models are opened too
            w = W.HTML(value=str(i))
            k += 1
    total_msgs = small.action_pacer.pauses * 8 + small.action_pacer.count
    assert small.action_pacer.pauses - n0 == total_msgs // 8
    assert total_msgs >= 37 * 1                                                        # at least one message per widget (more: layout and style models)
    assert 0 <= small.action_pacer.count < 8


def test_a_pacer_that_is_already_active_is_never_doubled(small):
    def paced(self, *a, **k):                                                          # the wrapper of the NB-LAB launch cell: a function named 'paced'
        return orig(self, *a, **k)
    orig = W.Widget.open
    W.Widget.open = paced
    try:
        saved = class_attrs()
        with small._action_paced():
            assert class_attrs() == saved and not small._action_entered                # nothing patched, nothing to restore
        assert class_attrs() == saved and small._action_depth == 0
    finally:
        W.Widget.open = orig
    assert not A.widget_pacing_active()


def test_two_threads_inside_the_context_leave_the_class_restored_exactly_once(small):
    before = class_attrs()
    barrier = threading.Barrier(2)
    seen = []

    def worker():
        with small._action_paced():
            barrier.wait(timeout=10)                                                   # both threads are inside at the same time
            seen.append(all(getattr(getattr(W.Widget, n), "_fmcw_paced", False) for n in ATTRS))
            barrier.wait(timeout=10)
    ts = [threading.Thread(target=worker) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(20) for t in ts]
    assert seen == [True, True]
    assert class_attrs() == before and small._action_depth == 0 and not small._action_entered


def test_many_overlapping_threads_never_leave_the_class_patched(small):
    before = class_attrs()
    errs = []

    def worker():
        try:
            for _ in range(40):
                with small._action_paced():
                    with small._action_paced():
                        W.HTML(value="x")
        except BaseException as exc:                                                   # recorded, never hidden
            errs.append(repr(exc))
    ts = [threading.Thread(target=worker) for _ in range(6)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert errs == [] and class_attrs() == before and small._action_depth == 0 and not small._action_entered


def _install_recorder(monkeypatch):
    """An independent message counter on Widget.open / _send, installed BEFORE any pacer (the pacer then wraps it: every message sent inside the context is counted once here)."""
    n = [0]
    o_open, o_send = W.Widget.open, W.Widget._send

    def rec_open(self, *a, **k):
        r = o_open(self, *a, **k)
        n[0] += 1
        return r

    def rec_send(self, *a, **k):
        r = o_send(self, *a, **k)
        n[0] += 1
        return r
    monkeypatch.setattr(W.Widget, "open", rec_open)
    monkeypatch.setattr(W.Widget, "_send", rec_send)
    return n


def test_a_state_commit_and_a_deferred_call_send_their_traffic_under_the_pacer(small, monkeypatch):
    """The wiring: a commit (the user's 'Add target') and a debounced call run inside the pacing context, whose pause counter then grows; the class is restored after each.
    I1 (2026-11-30; build_lab/I1/IMPLEMENTATION_NOTES.md, part 'Stale pins', P3): the former pin `grown > 100` pause units (> 800 messages) rested on the PRE-B2a burst (2 900+
    messages per added target); B2a (c6cccc6) cut this fixture's burst to 460 messages (57.5 pause units; build_lab/I1/verify/pins_measure_r02_unit.out.txt). Re-derived: (1) EXACT
    accounting against an independent recorder (every message of the commit passes through the pacer: messages counted by the pacer == messages sent), (2) the paced and the unpaced
    (pace=False) twin send the SAME traffic (the pacer changes the timing, never the content), (3) non-vacuity from the pacer constants: the burst exceeds what the pacer lets through
    in ONE second, batch * (1 s / pause + 1) = 408 (DERIVED), so the bound is binding for this action (MEASURED 460)."""
    rec = _install_recorder(monkeypatch)
    before = class_attrs()
    batch, pause = small.pace
    p0 = small.action_pacer.pauses + small.action_pacer.count / 8.0
    r0, s_before = rec[0], small.store.state
    small.targets.add()                                                                # commit + rebuild of the rows of every scope
    assert class_attrs() == before
    sent = rec[0] - r0
    grown = small.action_pacer.pauses + small.action_pacer.count / 8.0 - p0
    assert grown * batch == sent, (grown, sent)                                        # (1) every message of the action went through the pacer (exact)
    twin = A.LabApp(blocks=("B1", "B4"), backend="manual", debounce_s=0.0, pace=False)
    assert twin.action_pacer is None and twin.store.state == s_before                   # same blocks, same starting state
    t0 = rec[0]
    twin.targets.add()
    assert rec[0] - t0 == sent, (rec[0] - t0, sent)                                     # (2) the unpaced control sends the same messages
    assert sent > batch * (1.0 / pause + 1), (sent, batch * (1.0 / pause + 1))          # (3) DERIVED 408 per second: the pacing bound binds (MEASURED 460)
    p1 = small.action_pacer.pauses
    small.ctrl.debouncer.call("r02-probe", lambda: [W.HTML(value="y") for _ in range(40)])
    small.ctrl.debouncer.flush()
    assert small.action_pacer.pauses > p1 and class_attrs() == before                  # 40 widgets x >= 3 models each: more than 15 pauses


def test_the_build_and_start_pacer_semantics_of_the_existing_contract_are_unchanged(small):
    small.start()
    assert class_attrs() == {n: getattr(W.Widget, n) for n in ATTRS} and not A.widget_pacing_active()
    assert small.pacer is not None and small.pace == (8, 0.02)


# ---------------------------------------------------------------------------------------------------------------- the target lifecycle (success and failure paths)
@pytest.fixture(scope="module")
def world():
    return make_app(blocks=L.BLOCKS)


def ids(app):
    return tuple(t.id for t in app.store.state.targets.targets)


def test_eight_additions_keep_rows_state_and_summary_in_step_and_the_ninth_is_refused_by_name(world):
    app = world
    app.targets.reference()                                                            # known starting point: the reference scene of the scale
    start = ids(app)
    while len(ids(app)) > 1:
        app.targets.remove(ids(app)[-1])
    assert len(ids(app)) == 1
    for k in range(2, 9):
        h0 = app.config_hash()
        app.targets.add()
        assert len(ids(app)) == k and set(app.targets._rows) == set(ids(app)) and app.config_hash() != h0
        assert all("range_m" in app.targets.row(t)["fields"] for t in ids(app))                 # a control row exists for every target (scope 4)
        assert {f"targets[{t}].range_m" for t in ids(app)} <= set(app.ctrl.rows)                  # and the controller knows every one of them
    assert len(ids(app)) == L.MAX_TARGETS == 8
    h8 = app.config_hash()
    app.targets.add()                                                                  # beyond the maximum
    msg = "".join(c for c in app.targets.message.value if c.isprintable())
    assert "REFUSED" in msg and "targets" in msg and "8" in msg                        # a named refusal in the message strip, not a traceback
    assert len(ids(app)) == 8 and app.config_hash() == h8                              # nothing changed
    assert start                                                                       # (the starting list existed)


def test_removing_down_to_one_target_then_the_last_remove_is_refused_by_name_and_its_button_is_disabled(world):
    app = world
    while len(ids(app)) > 1:
        app.targets.remove(ids(app)[-1])
    last = ids(app)[0]
    assert app.targets.row(last)["remove"].disabled is True                           # the last target cannot be removed (the button says so)
    h = app.config_hash()
    app.targets.remove(last)                                                           # the same operation through the API: a named refusal
    assert "REFUSED" in app.targets.message.value and ids(app) == (last,) and app.config_hash() == h
    with pytest.raises(L.LabRefusal) as exc:
        CB.remove_target(app.store.state, last)                                        # the compute layer's own refusal names the parameter
    assert exc.value.parameter == "targets"


def test_removing_the_only_enabled_target_is_a_named_refusal_in_scope_4_not_a_python_error(world):
    app = world
    first = ids(app)[0]
    app.store.set(f"targets[{first}].enabled", False)
    app.settle()
    assert app.ctrl.block_status("B4") == "REFUSED"
    why = app.ctrl._status_text("B4", "REFUSED")
    assert "no enabled target" in why                                                  # the refusal names its cause
    app.store.set(f"targets[{first}].enabled", True)
    app.settle()
    assert app.ctrl.block_status("B4") == "CURRENT"


def test_an_invalid_value_in_a_target_row_is_refused_with_the_named_parameter_and_the_state_keeps_its_value(world):
    app = world
    first = ids(app)[0]
    row = app.ctrl.rows[f"targets[{first}].range_m"]
    before = app.store.state.targets.by_id(first).range_m
    h = app.config_hash()
    app.ctrl._widget_changed(row, -5.0)                                                # the callback the widget calls on an edit: a negative range is outside the legal domain (R > 0)
    assert app.store.state.targets.by_id(first).range_m == before and app.config_hash() == h         # never clamped silently, never accepted
    assert "range_m" in row.chip.value and "must be" in row.chip.value                  # the chip names the parameter and the rule (display unit: m)
    with pytest.raises(L.LabRefusal) as exc:
        L.set_field(app.store.state, f"targets[{first}].range_m", -5.0)                # the core's own refusal (independent of the widget path)
    assert "range_m" in exc.value.parameter

def test_after_adds_edits_and_removes_scopes_4_to_9_equal_a_fresh_independent_run_of_the_same_state():
    """The lifecycle ends in a state whose displayed results (the cached result of every scope) are exactly what an INDEPENDENT fresh runner computes for that state (array hashes)."""
    app = make_app()
    assert ids(app) == ("t1",)
    app.targets.add()
    app.targets.add()
    t2, t3 = ids(app)[1], ids(app)[2]
    app.store.set(f"targets[{t2}].range_m", app.store.state.targets.by_id(t2).range_m + 0.25)
    app.store.set(f"targets[{t3}].enabled", False)
    app.targets.remove(t3)
    app.settle()
    app.ctrl.run()
    app.settle()
    st = app.store.state
    assert len(st.targets.targets) == 2 and {b: app.ctrl.block_status(b) for b in L.BLOCKS} == {b: "CURRENT" for b in L.BLOCKS}
    ref = oracle_run(st)
    for b in ("B4", "B5", "B6", "B7", "B8", "B9"):
        assert block_array_hashes(app.ctrl.result(b)) == block_array_hashes(ref[b]), b