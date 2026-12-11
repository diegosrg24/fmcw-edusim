"""R02b fix pass 2 (finding R02bV-01, MAJOR: one fresh browser session had a dead 'Add target' button, cause not identified). SYNTHETIC; no kernel, no browser.

One of the two branches the verifier could not separate is 'a callback failed silently before the commit'. That branch EXISTED in the code: the editor caught only named refusals
(`LabRefusal`), so any other exception of add / remove / reference / load scene (a defect, or `lab_core.LabListenerError` when a store listener raised after the commit) went to
ipywidgets' `CallbackDispatcher`, which hands it to IPython's `showtraceback` (in a kernel: a comm-parented stream that no notebook cell shows) or, without IPython, to a log
warning. The page then shows exactly what session 5 showed: no new row, the previous message, no console error.

These tests pin the corrected contract: such a failure is RECORDED (`errors`) and DISPLAYED (editor message line + controller message, level ERROR, with whether the configuration
changed), and nothing reaches the dispatcher. Oracles independent of the code under test: the state is read through lab_core; 'nothing reached the dispatcher' is read from the
log records ipywidgets itself emits (a positive control shows that this oracle sees a swallowed callback exception); the failures are injected with monkeypatch, never by the
code under test. A named refusal stays REFUSED (not ERROR)."""
import logging

import pytest

from test_lab_ui_common import make_ctrl  # noqa: F401  (sets sys.path)
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import lab_view_b as V
from test_lab_view_b_common import World

W = U.W
SWALLOWED = "Exception in callback"          # the warning text of ipywidgets' CallbackDispatcher when no IPython shell is running (the dispatcher's own message)


def dispatcher_swallowed(caplog) -> list:
    return [r for r in caplog.records if SWALLOWED in r.getMessage()]


class Boom(RuntimeError):
    pass


def boom(*_a, **_k):
    raise Boom("injected failure")


def test_positive_control_the_log_oracle_sees_an_exception_the_ipywidgets_dispatcher_swallows(caplog):
    b = W.Button(description="x")
    b.on_click(boom)
    with caplog.at_level(logging.WARNING):
        b.click()                                                            # does NOT raise: ipywidgets swallows it
    assert dispatcher_swallowed(caplog), "the oracle must see a swallowed callback exception, else the tests below prove nothing"
    b.close()


# ---------------------------------------------------------------------------------------------------------------- lab_ui.TargetTable
def test_table_add_failure_before_the_commit_is_recorded_and_shown_and_nothing_changes(monkeypatch, caplog):
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    st0, boxes = c.state, tuple(tt.rows_box.children)
    monkeypatch.setattr(L, "add_target", boom)
    with caplog.at_level(logging.WARNING):
        tt.add_button.click()
    assert not dispatcher_swallowed(caplog)
    assert c.state is st0 and tuple(tt.rows_box.children) == boxes          # nothing was committed
    assert "ERROR" in tt.message.value and "injected failure" in tt.message.value and "unchanged" in tt.message.value
    assert "ERROR" in c.message.value and "add target failed" in c.message.value
    assert len(tt.errors) == 1 and isinstance(tt.errors[0][1], Boom) and ("target_error", "add target", "Boom") in c.events


def test_table_listener_failure_after_the_commit_says_the_configuration_changed(caplog):
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    n0 = len(c.state.targets.targets)
    c.store.subscribe(boom)                                                  # another component's listener raises AFTER the commit
    with caplog.at_level(logging.WARNING):
        tt.add_button.click()
    assert not dispatcher_swallowed(caplog)
    assert len(c.state.targets.targets) == n0 + 1                            # committed (lab_core: the state is never rolled back)
    new = c.state.targets.targets[-1].id
    assert tt._ids[-1] == new and tt.row(new)["box"] in tt.rows_box.children  # the editor's own listener ran: the row is there
    assert "ERROR" in tt.message.value and "WAS changed" in tt.message.value
    assert isinstance(tt.errors[-1][1], L.LabListenerError)


def test_table_remove_and_reference_failures_are_shown(monkeypatch, caplog):
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    tt.add_button.click()
    st0 = c.state
    monkeypatch.setattr(L, "remove_target", boom)
    monkeypatch.setattr(L, "set_field", boom)
    with caplog.at_level(logging.WARNING):
        tt.row("t2")["remove"].click()
        assert "remove t2 failed" in tt.message.value and "ERROR" in tt.message.value
        tt.ref_button.click()
        assert "reference scene failed" in tt.message.value
    assert not dispatcher_swallowed(caplog) and c.state is st0 and len(tt.errors) == 2


def test_table_named_refusal_stays_refused_not_error():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    for _ in range(L.MAX_TARGETS):
        tt.add_button.click()
    assert len(c.state.targets.targets) == L.MAX_TARGETS
    assert "REFUSED" in tt.message.value and "ERROR" not in tt.message.value and tt.errors == []


# ---------------------------------------------------------------------------------------------------------------- lab_view_b.TargetEditor (scope 4)
@pytest.fixture(scope="module")
def w():
    return World(blocks=("B4",))


@pytest.mark.parametrize("what, patch, act", [
    ("add target", "add_target", lambda te: te.add_button.click()),
    ("reference scene", "load_reference_scene", lambda te: te.ref_button.click()),
    ("remove t1", "remove_target", lambda te: te.row("t1")["remove"].click()),
])
def test_editor_failure_before_the_commit_is_recorded_and_shown(w, monkeypatch, caplog, what, patch, act):
    te = w.panels["B4"].targets
    if len(w.state.targets.targets) < 2:
        te.add()                                                             # 'remove' needs two targets (the last one is a refusal)
    st0, n_err = w.state, len(te.errors)
    monkeypatch.setattr(V.CB, patch, boom)
    with caplog.at_level(logging.WARNING):
        act(te)
    assert not dispatcher_swallowed(caplog)
    assert w.state is st0
    assert "ERROR" in te.message.value and f"{what} failed" in te.message.value and "unchanged" in te.message.value
    assert "ERROR" in w.ctrl.message.value and len(te.errors) == n_err + 1 and isinstance(te.errors[-1][1], Boom)


def test_editor_load_scene_failure_is_shown(w, monkeypatch, caplog):
    te = w.panels["B4"].targets
    names = [v for _l, v in te.ref_select.options if v]
    assert names, "no reference scene offered at this scale"
    te.ref_select.value = names[0]
    st0 = w.state
    monkeypatch.setattr(V.CB, "load_reference_scene", boom)
    with caplog.at_level(logging.WARNING):
        te.ref_load.click()
    assert not dispatcher_swallowed(caplog) and w.state is st0
    assert f"load scene {names[0]} failed" in te.message.value and "ERROR" in te.message.value
    te.ref_select.value = te.ref_select.options[0][1]


def test_editor_listener_failure_after_the_commit_is_shown_and_the_row_exists(w, caplog):
    te = w.panels["B4"].targets
    while len(w.state.targets.targets) > 1:
        te.remove(te._ids[-1])
    n0 = len(w.state.targets.targets)
    w.store.subscribe(boom)
    try:
        with caplog.at_level(logging.WARNING):
            te.add_button.click()
    finally:
        w.store._listeners.remove(boom)
    assert not dispatcher_swallowed(caplog)
    assert len(w.state.targets.targets) == n0 + 1
    new = w.state.targets.targets[-1].id
    assert te.row(new)["box"] in te.rows_box.children
    assert "ERROR" in te.message.value and "WAS changed" in te.message.value and isinstance(te.errors[-1][1], L.LabListenerError)
    w.settle()


def test_editor_success_and_refusal_paths_are_unchanged(w):
    te = w.panels["B4"].targets
    n_err = len(te.errors)
    te.add_button.click()
    assert "INFO" in te.message.value and "added" in te.message.value and "ERROR" not in te.message.value
    while len(w.state.targets.targets) < L.MAX_TARGETS:
        te.add()
    te.add_button.click()
    assert "REFUSED" in te.message.value and "ERROR" not in te.message.value and len(te.errors) == n_err
    w.settle()
