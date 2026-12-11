"""R02c fix pass 1 (R02cV-01): the scope-8 'Apply example' click and an edit of a target row that run on DIFFERENT kernel threads never undo each other.

MEASURED in the real stack (build_lab/R02c/verify/v_kernel_window_adc.py, real ipykernel 7.4, JupyterLab perCommTarget routing emulated): the example buttons were made by
the launch cell, so their click runs on the MAIN thread, while an edit of a target-row control runs on the comm SUBSHELL thread. `lab_view_c.ScopePanel.apply_example` computes
`K.apply_adc_example(self.store.state, ...)` OUTSIDE the lock that serialises the commits and then `store.replace`s it: an edit committed in between was silently reverted
(edit_kept 0 / 2 before this pass). The fix (lab_app.LabApp._lock_editor) makes the read and the replace one critical section under UI_LOCK.

The interleaving is FORCED (no timing luck): the first party is held between its READ of the state and its COMMIT (a wrapper of the function that computes its new state waits
for an event), the second party runs in another thread meanwhile. The click goes through the real button (`Button.click()` -> the panel's on_click lambda, which looks
`apply_example` up at call time), exactly the path of a frontend click.
Oracle (independent of the code under test): the final state holds BOTH changes: the edited value is the value set, and the ADC fields are the literal values of the researcher's
synthetic example (10 bit, 5 V or 1.1 V reference, unipolar, DC bias V_ref / 2 with the bias box checked), written here as constants, not read from lab_compute_c.
NEGATIVE CONTROL: `R02C_CODE_ROOT=build_lab/R02c/snap/fix` (the R02c package before this pass) runs the same tests on the code without the fix (they fail)."""
import os
import sys
import threading

import pytest

if os.environ.get("R02C_CODE_ROOT"):                     # negative control on a frozen package (the file is then run alone)
    sys.path.insert(0, os.environ["R02C_CODE_ROOT"])

pytest.importorskip("ipywidgets")
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from test_lab_app_common import make_app  # noqa: E402

WAIT_OTHER_S = 3.0          # how long the held party waits for the other one to reach / pass its read; with the fix the other one is BLOCKED on the lock and this expires by design

# the researcher's synthetic examples (brief 2026-11-30, scope 8): name -> (n_bits, v_ref_v, input_range, offset_v with the bias box checked = V_ref / 2)
EXAMPLES = {
    "10 bit, 5 V reference, unipolar": (10, 5.0, "unipolar", 2.5),
    "10 bit, 1.1 V reference, unipolar": (10, 1.1, "unipolar", 0.55),
}


@pytest.fixture(scope="module")
def app():
    a = make_app()
    p8 = a.panels["B8"]
    p8.example_bias.value = True
    return a


def _base(app, value):
    """A known reflection_mag of the last target and a known ADC configuration (12 bit / 2 V, so that either example is a visible change)."""
    st = app.store.state
    tid = st.targets.targets[-1].id
    app.store.set_many({f"targets[{tid}].reflection_mag": value, "adc.n_bits": 12, "adc.v_ref_v": 2.0})
    app.settle()
    st = app.store.state
    assert st.targets.by_id(tid).reflection_mag == value and st.adc.n_bits == 12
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


def _check(app, tid, value, example):
    st = app.store.state
    n_bits, v_ref, rng, off = EXAMPLES[example]
    assert st.targets.by_id(tid).reflection_mag == pytest.approx(value, abs=0, rel=0), "the edit was reverted by the example's stale replace"
    assert (st.adc.n_bits, st.adc.input_range) == (n_bits, rng), "the example's ADC fields were not applied"
    assert st.adc.v_ref_v == pytest.approx(v_ref, abs=0, rel=0)
    assert st.adc.offset_v == pytest.approx(off, rel=0, abs=0)     # exact: halving a binary float is exact and commutes with rounding, so 0.5 * fl(1.1) == fl(0.55)


def test_the_click_path_uses_the_locked_handler(app):
    """The buttons' lambdas look `apply_example` up at call time, so the instance attribute set by lab_app is the one a click runs (structural precondition of the fix)."""
    p8 = app.panels["B8"]
    assert "apply_example" in vars(p8), "lab_app did not wrap the panel's apply_example"
    assert getattr(vars(p8)["apply_example"], "__wrapped__", None) is not None


@pytest.mark.parametrize("example", list(EXAMPLES))
def test_an_edit_committed_before_an_example_click_is_never_reverted(app, monkeypatch, example):
    """The measured order (v_kernel_window_adc): the EDIT reads the state and is held before its commit, the example click runs meanwhile on another thread, then the edit commits.
    Without the fix the click read the state before the edit's commit and replaced it after: the edit was lost."""
    tid = _base(app, 0.8)
    path = f"targets[{tid}].reflection_mag"
    read, go = _held(monkeypatch, L, "set_field", lambda a: len(a) >= 2 and a[1] == path)
    te, eb = _run("r02c-held", lambda: app.store.set(path, 0.67))
    assert read.wait(30), "the edit never computed its state"
    tc, cb = _run("r02c-other", app.panels["B8"].example_buttons[example].click)     # the one-click button of the example (the MAIN-thread click in the real stack)
    tc.join(WAIT_OTHER_S)                                     # without the fix the click reads the stale state here; with it, it waits for the edit's lock
    go.set()
    te.join(60); tc.join(120)
    assert not te.is_alive() and not tc.is_alive()
    assert "exc" not in eb and "exc" not in cb, (eb, cb)
    app.settle()
    _check(app, tid, 0.67, example)


@pytest.mark.parametrize("example", list(EXAMPLES))
def test_an_example_computed_before_an_edit_never_reverts_the_edit(app, monkeypatch, example):
    """The other order: the CLICK reads the state and builds the example's state (held), the edit runs meanwhile on another thread, then the click replaces."""
    tid = _base(app, 0.8)
    path = f"targets[{tid}].reflection_mag"
    read, go = _held(monkeypatch, K, "apply_adc_example", lambda a: True)
    tc, cb = _run("r02c-held", app.panels["B8"].example_buttons[example].click)
    assert read.wait(30), "the example never computed its state"
    te, eb = _run("r02c-other", lambda: app.store.set(path, 0.6))
    te.join(WAIT_OTHER_S)
    go.set()
    tc.join(120); te.join(60)
    assert not te.is_alive() and not tc.is_alive()
    assert "exc" not in eb and "exc" not in cb, (eb, cb)
    app.settle()
    _check(app, tid, 0.6, example)
