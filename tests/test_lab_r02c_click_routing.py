"""R02c (R02bV-01 focused diagnosis): 'Add target' clicked IMMEDIATELY after an edit of the newest row, in a REAL ipykernel driven the way JupyterLab 4.6 drives it.

JupyterLab 4.6's default `commsOverSubshells = perCommTarget` sends every widget comm_msg with `header.subshell_id` = ONE kernel subshell created for the comm target;
ipykernel 7.4 then routes each comm_msg to the subshell of the parent of the LAST message the kernel published on that comm (`BaseComm._reply_subshell_for`).
This test emulates exactly that (a subshell created on the control channel, every widget message carrying its id) with jupyter_client, without a browser:

* test_edit_then_add_immediately: Add, three keyboard-like value updates of the NEWEST row's reflection_mag slider, then Add with NO delay, then Add again with no delay.
  Oracles (independent of the editor code): the kernel state (`APP.ctrl.state`, read on the main shell after the fact) has exactly one more target per click (no lost
  click, no double add), the edited value is the last value sent (no lost update), every click and every update was answered by an IOPub 'idle' status whose parent is
  that message (the frontend's widget throttling waits for it), no editor error, no orphan stderr / error.
* test_environment_fact_click_and_edit_threads: ENVIRONMENT FACT the R02c analysis rests on (a canary if ipykernel / JupyterLab change the routing): the Add button,
  created while a cell ran on the main shell, has its clicks handled on the MAIN thread; the controls of a row created inside an Add click have their messages handled on
  the comm-target SUBSHELL thread.
"""
import queue
import time

import pytest

pytest.importorskip("jupyter_client")
pytest.importorskip("ipywidgets")
import lab_kernel_harness as KH  # noqa: E402

SETUP = r'''
import threading
import ipywidgets as W
from fmcwsim import lab_core as L, lab_ui as U, lab_app as A
ENV = U.guard_setup()
APP = A.LabApp(debounce_s=0.25, size_px=(840, 0), export_dir=r"@EXPORT@")
APP.start()
APP.show()
_THREADS = []
def _spy_comm(kind, w):
    # the thread that HANDLES a comm message from the frontend (not a value change made by the kernel itself)
    orig = w._handle_msg
    def handle(msg, _orig=orig):
        _THREADS.append((kind, threading.current_thread().name))
        return _orig(msg)
    w.comm.on_msg(handle)
_spy_comm("add", APP.targets.add_button)
def _newest():
    st = APP.ctrl.state; tid = st.targets.targets[-1].id
    sl = APP.targets.row(tid)["fields"]["reflection_mag"].widget
    if not getattr(sl, "_r02c_seen", False):
        _spy_comm("edit", sl); sl._r02c_seen = True
    return dict(n=len(st.targets.targets), tid=tid, slider=sl.model_id, value=sl.value, step=sl.step, lo=sl.min)
'''


class _Frontend:
    """The widget side of JupyterLab 4.6 (perCommTarget): one subshell, every comm_msg carries its id; IOPub is drained in the caller's waits."""

    def __init__(self, ks):
        self.ks, self.kc = ks, ks.kc
        m = self.kc.session.msg("create_subshell_request", {})
        self.kc.control_channel.send(m)
        rep = self.kc.get_control_msg(timeout=30)
        assert rep["content"].get("status") == "ok", rep["content"]
        self.subshell = rep["content"]["subshell_id"]
        self.idle_parents = set()
        self.errors = []

    def send(self, comm_id, data):
        m = self.kc.session.msg("comm_msg", {"comm_id": comm_id, "data": data})
        m["header"]["subshell_id"] = self.subshell
        self.kc.shell_channel.send(m)
        return m["header"]["msg_id"]

    def click(self, comm_id):
        return self.send(comm_id, {"method": "custom", "content": {"event": "click"}})

    def update(self, comm_id, value):
        return self.send(comm_id, {"method": "update", "state": {"value": value}, "buffer_paths": []})

    def pump(self, seconds):
        t0 = time.time()
        while time.time() - t0 < seconds:
            try:
                msg = self.kc.get_iopub_msg(timeout=0.05)
            except queue.Empty:
                continue
            if msg["msg_type"] == "status" and msg["content"].get("execution_state") == "idle":
                self.idle_parents.add(msg["parent_header"].get("msg_id"))
            self.ks._note_orphan(msg)

    def wait_idle_of(self, mids, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout and not set(mids) <= self.idle_parents:
            self.pump(0.2)
        return set(mids) - self.idle_parents


def _n(ks):
    return ks.eval_json("len(APP.ctrl.state.targets.targets)")


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    exports = tmp_path_factory.mktemp("r02c_exports")
    with KH.KernelSession() as ks:
        ks.run(SETUP.replace("@EXPORT@", str(exports)), timeout=900)
        fe = _Frontend(ks)
        yield ks, fe


def test_edit_then_add_immediately(lab):
    ks, fe = lab
    add = ks.eval_json("APP.targets.add_button.model_id")
    n0 = _n(ks)
    sent = [fe.click(add)]
    assert not fe.wait_idle_of(sent, 120), "the first Add click was never answered by an idle status"
    assert _n(ks) == n0 + 1
    row = ks.eval_json("_newest()")
    step = row["step"] or 0.01
    values = [max(row["lo"], round(row["value"] - (j + 1) * step, 10)) for j in range(3)]
    ups = []
    for v in values:                                            # keyboard-like: three ArrowLeft, 30 ms apart
        ups.append(fe.update(row["slider"], v))
        time.sleep(0.03)
    c1 = fe.click(add)                                          # NO delay after the edit
    c2 = fe.click(add)                                         # and no delay after that click
    missing = fe.wait_idle_of(ups + [c1, c2], 180)
    assert not missing, f"messages never answered by an idle status (lost / stranded): {missing}"
    assert _n(ks) == n0 + 3, "each click adds exactly one target (no lost click, no double add)"
    got = ks.eval_json(f"APP.ctrl.state.targets.by_id({row['tid']!r}).reflection_mag")
    assert got == pytest.approx(values[-1], rel=0, abs=1e-12), "the last edit sent is the state's value (no lost update)"
    assert ks.eval_json("[str(e[1]) for e in APP.targets.errors]") == []
    msg = ks.eval_json("APP.targets.message.value")
    assert "INFO" in msg and "added" in msg, msg
    ks.assert_no_orphans()


def test_environment_fact_click_and_edit_threads(lab):
    ks, fe = lab
    threads = ks.eval_json("_THREADS")
    adds = {t for k, t in threads if k == "add"}
    edits = {t for k, t in threads if k == "edit"}
    assert adds == {"MainThread"}, threads
    assert edits == {f"subshell-{fe.subshell}"}, threads
