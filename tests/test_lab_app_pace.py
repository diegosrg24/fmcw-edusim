"""A2a FIX PASS - ui-A2a-R01: building the whole laboratory in ONE cell emitted 12 000 IOPub messages in 6 s (about 2000 per second), twice the DEFAULT output limit of a local Jupyter server
(1000 messages/s and 1 MB/s over 3 s): the frontend then drops widgets ('IOPub message rate exceeded', blank tab titles). `lab_app.WidgetPacer` bounds the traffic of the build and of
`start()`: the kernel sleeps `pause_s` after every `batch` widget messages (`Widget.open` and `Widget._send`), so the rate cannot exceed batch / pause_s (8 / 0.02 s = 400 per second, DERIVED),
whatever the machine.

Part 1 (in-process): the pacer counts exactly the widget messages (an independent counter wrapped BEFORE the pacer), pauses once per `batch`, restores the class on exit (also after an
exception), is never doubled, and `resolve_pace` decides as documented (no kernel: none; a kernel: the default pace; Colab / FMCW_LAB_NO_PACE=1 / an active pacer: none; a bad value: LabRefusal
'pace'). Part 2 (a REAL kernel, tests/lab_kernel_harness.py): the IOPub messages of a default `LabApp(...)` build + `start()` are counted with their arrival times: in every 3 s window the
count stays below the server's 3000 messages and 3 MB; the same build with `pace=False` is measured as the control. Part 3: the browser test with the DEFAULT server limits is
tests/test_lab_app_browser_rate.py. SYNTHETIC. The bound of 3000 messages / 3 MB per 3 s is the documented default of jupyter_server (ServerApp.iopub_msg_rate_limit 1000, iopub_data_rate_limit
1 000 000, rate_limit_window 3 s)."""
import json
import queue
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import ipywidgets as W  # noqa: E402

import lab_kernel_harness as KH  # noqa: E402
from fmcwsim import lab_app as A  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

MSG_LIMIT_3S, BYTES_LIMIT_3S = 3000, 3_000_000


# ---------------------------------------------------------------------------------------------------------------- part 1: the pacer
@pytest.fixture()
def counter():
    """An independent message counter wrapped BEFORE the pacer (so the pacer's wrapper calls it): counts every Widget.open and Widget._send."""
    saved = {n: getattr(W.Widget, n) for n in ("open", "_send")}
    box = {"n": 0}

    def wrap(orig):
        def counted(self, *a, **k):
            box["n"] += 1
            return orig(self, *a, **k)
        return counted
    for n, f in saved.items():
        setattr(W.Widget, n, wrap(f))
    yield box
    for n, f in saved.items():
        setattr(W.Widget, n, f)


def test_the_pacer_sleeps_once_per_batch_of_widget_messages_and_restores_the_class(counter, monkeypatch):
    sleeps = []
    monkeypatch.setattr(A.time, "sleep", lambda s: sleeps.append(s))
    before = {n: getattr(W.Widget, n) for n in ("open", "_send")}
    with A.WidgetPacer(batch=5, pause_s=0.02) as p:
        assert A.widget_pacing_active()
        for i in range(12):
            W.Button(description=f"b{i}")
        n_inside = counter["n"]
    assert n_inside >= 12 and p.pauses == n_inside // 5 and len(sleeps) == p.pauses and set(sleeps) == {0.02}      # one pause per full batch, exactly
    assert {n: getattr(W.Widget, n) for n in ("open", "_send")} == before and not A.widget_pacing_active()
    with pytest.raises(RuntimeError):                                                     # restored after an exception too
        with A.WidgetPacer(batch=5, pause_s=0.0):
            raise RuntimeError("boom")
    assert {n: getattr(W.Widget, n) for n in ("open", "_send")} == before


def test_the_rate_bound_is_batch_over_pause_and_below_the_server_limit():
    assert A.PACE_BATCH / A.PACE_PAUSE_S == pytest.approx(400.0)
    assert A.PACE_BATCH / A.PACE_PAUSE_S < 1000.0                                            # jupyter_server iopub_msg_rate_limit default
    assert 3.0 / A.PACE_PAUSE_S * A.PACE_BATCH + A.PACE_BATCH < MSG_LIMIT_3S                  # most messages in any 3 s window: 1208 < 3000
    for bad in ((0, 0.02), (3, -1.0)):
        with pytest.raises(L.LabRefusal) as e:
            A.WidgetPacer(*bad)
        assert e.value.parameter == "pace"


def test_resolve_pace_follows_the_documented_rules(monkeypatch):
    assert A.resolve_pace(False) is None and A.resolve_pace(True) == (A.PACE_BATCH, A.PACE_PAUSE_S) and A.resolve_pace((4, 0.5)) == (4, 0.5)
    with pytest.raises(L.LabRefusal) as e:
        A.resolve_pace("yes")
    assert e.value.parameter == "pace"
    monkeypatch.delenv("FMCW_LAB_NO_PACE", raising=False)
    assert A.resolve_pace(None) is None                                                       # pytest: no IPython kernel
    import IPython

    class FakeShell:
        kernel = object()
    monkeypatch.setattr(IPython, "get_ipython", lambda: FakeShell())
    assert A.resolve_pace(None) == (A.PACE_BATCH, A.PACE_PAUSE_S)                              # inside a kernel: paced
    monkeypatch.setenv("FMCW_LAB_NO_PACE", "1")
    assert A.resolve_pace(None) is None                                                       # the server was started with higher limits
    monkeypatch.delenv("FMCW_LAB_NO_PACE")
    monkeypatch.setitem(sys.modules, "google.colab", object())
    assert A.resolve_pace(None) is None                                                       # Colab has no such limit
    monkeypatch.delitem(sys.modules, "google.colab")
    monkeypatch.setattr(IPython, "get_ipython", lambda: type("Plain", (), {})())               # IPython without a kernel (a terminal)
    assert A.resolve_pace(None) is None
    monkeypatch.setattr(IPython, "get_ipython", lambda: FakeShell())
    with A.WidgetPacer(batch=1000, pause_s=0.0):
        assert A.resolve_pace(None) is None                                                   # a pacer is active (the launch cell of NB-LAB): never doubled


def test_a_launch_cell_that_paces_already_is_recognised_and_not_doubled():
    def paced(self, *a, **k):                                                                 # the wrapper of the NB-LAB launch cell: a function named 'paced'
        return orig(self, *a, **k)
    orig = W.Widget.open
    W.Widget.open = paced
    try:
        assert A.widget_pacing_active()
        app_pacer = A.LabApp.__new__(A.LabApp)
        app_pacer.pace = (8, 0.02)
        ctx = app_pacer._paced()
        assert ctx.__class__.__name__ == "nullcontext"
    finally:
        W.Widget.open = orig
    assert not A.widget_pacing_active()


def test_a_small_app_built_with_a_pace_pauses_and_restores_the_class_and_without_a_pace_does_not(monkeypatch):
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    before = {n: getattr(W.Widget, n) for n in ("open", "_send")}
    app = A.LabApp(blocks=("B1", "B2"), backend="manual", debounce_s=0.0, pace=(25, 0.0))
    assert app.pacer is not None and app.pacer.pauses >= 4 and app.pace == (25, 0.0)           # a small app still sends hundreds of widget messages
    app.start()
    assert {n: getattr(W.Widget, n) for n in ("open", "_send")} == before and not A.widget_pacing_active()
    plain_app = A.LabApp(blocks=("B1",), backend="manual", debounce_s=0.0)                    # in-process, no kernel: automatic = no pacing
    assert plain_app.pace is None and plain_app.pacer is None
    off = A.LabApp(blocks=("B1",), backend="manual", debounce_s=0.0, pace=False)
    assert off.pace is None and off.pacer is None


# ---------------------------------------------------------------------------------------------------------------- part 2: a real kernel
def _collect(ks, code, timeout=600):
    """Run `code` in the kernel and return the IOPub messages (all of them, widget traffic included) with arrival time and an estimate of their wire size."""
    msg_id = ks.kc.execute(code, store_history=False, allow_stdin=False)
    t0 = time.time()
    stamps, sizes, kinds = [], [], {}
    while True:
        try:
            msg = ks.kc.get_iopub_msg(timeout=5)
        except queue.Empty:
            if time.time() - t0 > timeout:
                raise TimeoutError("the kernel cell did not finish")
            continue
        if msg["parent_header"].get("msg_id") != msg_id and msg["msg_type"] not in ("comm_open", "comm_msg"):
            continue
        stamps.append(time.time() - t0)
        sizes.append(len(json.dumps({k: msg[k] for k in ("header", "parent_header", "metadata", "content")}, default=str)) + sum(len(b) for b in msg.get("buffers", [])))
        kinds[msg["msg_type"]] = kinds.get(msg["msg_type"], 0) + 1
        if msg["msg_type"] == "status" and msg["content"]["execution_state"] == "idle" and msg["parent_header"].get("msg_id") == msg_id:
            break
    ks.kc.get_shell_msg(timeout=30)
    peak_n = peak_b = j = acc = 0
    for i, s in enumerate(stamps):
        acc += sizes[i]
        while stamps[j] < s - 3.0:
            acc -= sizes[j]
            j += 1
        peak_n, peak_b = max(peak_n, i - j + 1), max(peak_b, acc)
    return dict(n=len(stamps), seconds=stamps[-1] if stamps else 0.0, peak_msgs_3s=peak_n, peak_bytes_3s=peak_b, kinds=kinds)


BUILD = '''
APP = A.LabApp(debounce_s=0.25, size_px=(840, 0), export_dir=r"@EXPORT@", @PACE@)
APP.start()
'''


@pytest.fixture(scope="module")
def ks():
    with KH.KernelSession() as k:
        k.run("import os; os.environ.pop('FMCW_LAB_NO_PACE', None)\nimport sys\nsys.path.insert(0, r%r)\nfrom fmcwsim import lab_core as L, lab_ui as U, lab_app as A\nENV = U.guard_setup()" % str(HERE.parent))
        yield k


def test_the_default_build_in_a_real_kernel_stays_below_the_default_server_limits_and_the_control_does_not_pace(ks, tmp_path):
    paced = _collect(ks, BUILD.replace("@EXPORT@", str(tmp_path)).replace("@PACE@", "pace=None"), timeout=900)
    assert ks.eval_json("[APP.pace, APP.pacer.pauses > 100, len(APP.panels)]") == [[A.PACE_BATCH, A.PACE_PAUSE_S], True, 9]             # automatic in a kernel; the default pace
    assert paced["peak_msgs_3s"] < MSG_LIMIT_3S and paced["peak_bytes_3s"] < BYTES_LIMIT_3S, paced                                      # DERIVED bound: 1208 messages per 3 s window
    assert paced["n"] > 5000 and paced["seconds"] > paced["n"] / 400.0 * 0.9, paced                                                    # the whole laboratory arrived, at the bounded pace
    ks.run("APP = None")
    control = _collect(ks, BUILD.replace("@EXPORT@", str(tmp_path)).replace("@PACE@", "pace=False"), timeout=900)
    assert control["n"] > 5000 and control["peak_msgs_3s"] > paced["peak_msgs_3s"], (control, paced)                                    # pacing is what lowers the peak
    # the laboratory built under the pacer is complete and working
    assert ks.eval_json("sorted(APP.status_summary()['blocks'].items())")[0] == ["B1", "CURRENT"]
    print("IOPUB build paced:", paced, "control (pace=False):", control)
