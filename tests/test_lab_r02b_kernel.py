"""R02b - the widget traffic of the target editor in a REAL Jupyter kernel, read on the CLIENT side of the iopub channel (no browser). SYNTHETIC. Run in its own pytest process.

ORACLE (independent of the code under test): the client counts the comm_open / comm_msg / comm_close messages that the kernel actually emitted for one execution (the frontend
receives exactly these); the expected numbers are the widget models of the new / removed row, counted in the kernel by a walk written HERE (children + layout + style), and the
ordering rule 'detach before close' is read from the order of the messages on the wire: the update of the rows container that drops the row must precede every comm_close."""
import json
import queue
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402

SETUP = r'''
import os
os.environ["FMCW_LAB_NO_PACE"] = "1"
import ipywidgets as W
from fmcwsim import lab_core as L, lab_ui as U, lab_view_b as V
ENV = U.guard_setup()
CTRL = U.LabController(L.LabStore(L.default_state("scaled_educational")), backend="manual", debounce_s=0.0)
TE = V.TargetEditor(CTRL)
ROOT = W.VBox([TE.widget])
CTRL._tags["app:root"] = ROOT                 # the displayed root of this test (the application tags its own root the same way)
def MODELS(root):
    out, stack = {}, [root]
    while stack:
        w = stack.pop()
        if id(w) in out:
            continue
        out[id(w)] = w
        for n in ("layout", "style"):
            x = getattr(w, n, None)
            if x is not None and hasattr(x, "comm") and hasattr(x, "get_state"):
                stack.append(x)
        stack.extend(getattr(w, "children", ()) or ())
    return [w.model_id for w in out.values()]
'''


@pytest.fixture(scope="module")
def ks():
    with KH.KernelSession() as k:
        r = k.run(SETUP)
        assert r.ok, r.error
        yield k


def counted(ks, code, timeout=120.0):
    """Execute `code`; return the comm messages of THAT execution in wire order: [(msg_type, comm_id, data)]."""
    kc = ks.kc
    msg_id = kc.execute(code, store_history=False, allow_stdin=False)
    out, err, t0 = [], None, time.time()
    while True:
        assert time.time() - t0 < timeout, "kernel execution did not finish"
        try:
            msg = kc.get_iopub_msg(timeout=5.0)
        except queue.Empty:
            continue
        if msg["parent_header"].get("msg_id") != msg_id:
            ks._note_orphan(msg)
            continue
        t, c = msg["msg_type"], msg["content"]
        if t in ("comm_open", "comm_msg", "comm_close"):
            out.append((t, c.get("comm_id"), c.get("data", {})))
        elif t == "error":
            err = c
        elif t == "status" and c["execution_state"] == "idle":
            break
    kc.get_shell_msg(timeout=30)
    assert err is None, err
    return out


def test_each_add_emits_exactly_the_models_of_the_new_row_and_a_removal_closes_them_after_the_detach(ks):
    for n in range(2, 9):
        msgs = counted(ks, "TE.add()")
        new = ks.eval_json("MODELS(TE.row(TE._ids[-1])['box'])")
        opens = [m for m in msgs if m[0] == "comm_open"]
        assert len(opens) == len(new) and {m[1] for m in opens} == set(new), (n, len(opens), len(new))     # nothing else is re-created, whatever n
        assert not [m for m in msgs if m[0] == "comm_close"]
        assert ks.eval_json("len(TE._ids)") == n
    rows_box = ks.eval_json("TE.rows_box.model_id")
    for tid in ("t8", "t7"):
        row = ks.eval_json(f"MODELS(TE.row('{tid}')['box'])")
        box = ks.eval_json(f"TE.row('{tid}')['box'].model_id")
        msgs = counted(ks, f"TE.remove('{tid}')")
        closes = [i for i, m in enumerate(msgs) if m[0] == "comm_close"]
        assert {msgs[i][1] for i in closes} == set(row) and len(closes) == len(row), tid                      # exactly the removed row's models are closed ...
        detach = [i for i, m in enumerate(msgs) if m[0] == "comm_msg" and m[1] == rows_box and "children" in json.dumps(m[2])
                  and ("IPY_MODEL_" + box) not in json.dumps(m[2])]
        assert detach and detach[0] < closes[0], tid                                                         # ... and only AFTER the container dropped the row
        assert not [m for m in msgs if m[0] == "comm_open"]
        assert all(("IPY_MODEL_" + x) not in json.dumps(m[2]) for m in msgs[closes[0]:] for x in row), tid   # nothing refers to a closed model afterwards
    assert ks.eval_json("list(TE._ids)") == ["t1", "t2", "t3", "t4", "t5", "t6"]
    edit = counted(ks, "TE.row('t2')['fields']['range_m'].widget.value = 3.3")
    assert not [m for m in edit if m[0] in ("comm_open", "comm_close")] and ks.eval_json("CTRL.state.targets.by_id('t2').range_m") == 3.3
    ks.assert_no_orphans()
