"""R02 - the widget traffic of ONE user action in a REAL Jupyter kernel (no browser). SYNTHETIC. Run in its own pytest process.

DEFECT (ui-A2b-R02): 'Add target' sent 2 900 (second target) to 5 100 (eighth target) widget messages within about one second from one kernel thread; the Jupyter server cannot drain its
ZeroMQ subscription that fast, ZeroMQ drops single messages of the burst (kernel-side journal vs the websocket frames of the page: 87 to 303 `comm_open` sent and never received per
failing session) and the frontend reports 'widget model not found'. FIX: `LabApp._action_paced` bounds the traffic of every state commit, deferred recomputation and Run at 8 messages per
0.02 s (the build's own bound).

ORACLE (independent of the code under test): a recorder installed on `ipywidgets.Widget.open / _send` BEFORE the pacer, so it stamps every message at the instant the kernel sends it
(`time.perf_counter`). DERIVED bound: after every 8 messages the pacer sleeps >= 0.02 s, so in ANY window of length W seconds at most 8 * (W / 0.02 + 1) messages are sent
(W = 1 s: 408). The unpaced control (`pace=False`, same action, same blocks) is MEASURED far above it (EMPIRICAL: 3 000+ messages per second in the browser campaign)."""
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402

BATCH, PAUSE = 8, 0.02

SETUP = r'''
import os
os.environ.pop("FMCW_LAB_NO_PACE", None)
import sys, time
sys.path.insert(0, r"@REPO@")
import ipywidgets as W
from fmcwsim import lab_core as L, lab_ui as U, lab_app as A
ENV = U.guard_setup()
REC = []                                                  # (perf_counter, kind) of every widget message at the instant it is sent
_o_open, _o_send = W.Widget.open, W.Widget._send
def _rec_open(self, *a, **k):
    r = _o_open(self, *a, **k); REC.append(time.perf_counter()); return r
def _rec_send(self, *a, **k):
    r = _o_send(self, *a, **k); REC.append(time.perf_counter()); return r
W.Widget.open, W.Widget._send = _rec_open, _rec_send
REC_OPEN, REC_SEND = _rec_open, _rec_send
def peak_window(ts, w=1.0):
    best, j = 0, 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > w: j += 1
        best = max(best, i - j + 1)
    return best
'''
BLOCKS = '("B1", "B2", "B3", "B4", "B5", "B6")'


@pytest.fixture(scope="module")
def ks():
    with KH.KernelSession() as k:
        k.run(SETUP.replace("@REPO@", str(HERE.parent)))
        yield k


def action(ks, pace):
    """Build an app (blocks 1-6, `pace`), start it, then add a target and let the deferred work run; return the sender-side timestamps of that action only."""
    ks.run(f"APP = A.LabApp(blocks={BLOCKS}, debounce_s=0.25, size_px=(840, 0), export_dir=r'{HERE.parent / 'build_lab' / 'R02' / 'out' / 'exports'}', pace={pace})\nAPP.start()")
    ks.run("N0 = len(REC)\nAPP.targets.add()\nAPP.targets.add()")                              # two additions: the ninth burst class of the campaign (thousands of messages each)
    time.sleep(12.0)                                                                           # the kernel loop runs the debounced recomputations / redraws while the cell is idle
    ks.run("pass")
    return ks.eval_json("[REC[N0:][0], REC[N0:][-1], len(REC) - N0, peak_window([t - REC[N0] for t in REC[N0:]], 1.0), peak_window([t - REC[N0] for t in REC[N0:]], 0.1)]")


def test_a_paced_add_target_never_exceeds_the_derived_message_bound_and_the_unpaced_control_does(ks):
    """I1 (2026-11-30; build_lab/I1/IMPLEMENTATION_NOTES.md, part 'Stale pins', P3): the former non-vacuity pins `n > 1500` (paced and control) rested on the PRE-B2a burst (2 900+
    messages per added target); B2a (c6cccc6) cut this action (two additions, blocks 1-6) to n = 1314 messages in BOTH runs (build_lab/I1/verify/pins_measure_r02_kernel.out.txt:
    paced peak 360 / 1 s, 40 / 0.1 s, span 4.3 s, 164 pauses; unpaced peak 1314 / 1 s, ~780 / 0.1 s, span 0.8 s). Re-derived from the pacer constants: the burst must exceed the
    one-second bound batch * (1 s / pause + 1) = 408 (so the bound is binding, not vacuous), the paced path never exceeds it (UNCHANGED: 408 / 1 s, 48 / 0.1 s), the paced span is at
    least (floor(n / batch) - 1) * pause (the sleeps really happen), and the unpaced control exceeds 2 x 408 (EMPIRICAL margin, measured 1314)."""
    t0, t1, n, peak1, peak01 = action(ks, "None")                                               # automatic: paced inside a real kernel
    bound = BATCH * (1.0 / PAUSE + 1)                                                          # 408 per second, DERIVED
    assert ks.eval_json("[APP.pace, APP.action_pacer is not None, APP.action_pacer.pauses >= int(%d // %d)]" % (n, BATCH)) == [[BATCH, PAUSE], True, True]
    assert n > bound, (n, bound)                                                               # the burst exceeds what the pacer lets through in one second (MEASURED 1314)
    assert peak1 <= bound, (peak1, bound)
    assert peak01 <= BATCH * (0.1 / PAUSE + 1), peak01                                         # 48 per 100 ms
    assert t1 - t0 >= (n // BATCH - 1) * PAUSE, (t1 - t0, n)                                   # DERIVED: >= floor(n / 8) - 1 sleeps of 0.02 s between the first and the last message
    # the class is restored after the action: the recorders are the outermost wrappers again
    assert ks.eval_json("[W.Widget.open is REC_OPEN, W.Widget._send is REC_SEND]") == [True, True]
    ks.run("APP = None")
    ctrl = action(ks, "False")                                                                  # the control: same blocks, same action, no pace
    assert ks.eval_json("[APP.pace, APP.action_pacer]") == [None, None]
    n_c, peak1_c = ctrl[2], ctrl[3]
    assert n_c > bound and peak1_c > 2 * bound, (n_c, peak1_c, bound)                          # without the bound: above 2 x 408 per second (EMPIRICAL margin; MEASURED 1314)
    print("R02 kernel: paced n=%d peak/1s=%d peak/0.1s=%d seconds=%.1f | control n=%d peak/1s=%d seconds=%.1f" % (n, peak1, peak01, t1 - t0, n_c, peak1_c, ctrl[1] - ctrl[0]))
