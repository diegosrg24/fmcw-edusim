"""Shared helpers of the A0b lab-UI tests (fmcwsim/lab_ui.py): controller factory, counting compute functions, brute-force oracles. No test here; SYNTHETIC."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402


def make_ctrl(state=None, *, costs=None, **kw):
    """A controller with the manual debouncer (the test calls `flush`), on `state` (default scene). costs: {block: ('auto'|'run', seconds)} overrides lab_core's cost model."""
    store = L.LabStore(state if state is not None else L.default_state())
    if costs is not None:
        kw["cost_class_fn"] = lambda b, s: costs[b][0] if b in costs else L.cost_class(b, s)
        kw["cost_estimate_fn"] = lambda b, s: costs[b][1] if b in costs else L.cost_estimate_s(b, s)
    return U.LabController(store, backend="manual", **kw)


class Counting:
    """A compute function that counts its calls and returns a one-trace result derived from the state it was given (so a test can check WHICH state it saw)."""

    def __init__(self, block, fail=None):
        self.block, self.calls, self.states, self.fail = block, 0, [], fail

    def __call__(self, state):
        self.calls += 1
        self.states.append(state)
        if self.fail is not None:
            raise self.fail
        g = state.generator
        t = np.linspace(0.0, 1.0, 11)
        return {"trace": L.Trace(f"y_{self.block}", t, g.f0_hz * t, "s", "Hz", block=self.block), "bw": g.bandwidth_hz}


def nearest_bruteforce(x, x0):
    """Oracle of the nearest-sample index: smallest |x - x0|, ties to the lower index (first minimum), by an explicit loop."""
    best, bi = None, -1
    for i, v in enumerate(x):
        d = abs(float(v) - float(x0))
        if best is None or d < best:
            best, bi = d, i
    return bi


def make_trace(name="y", n=2000, unit_x="s", unit_y="V", f=7.0, t1=0.02, complex_=False, block=""):
    t = np.linspace(0.0, t1, n)
    y = np.exp(2j * np.pi * f * t / t1) if complex_ else np.sin(2 * np.pi * f * t / t1)
    return L.Trace(name, t, y, unit_x, unit_y, block=block)


def simple_spec(plot_id="p", **kw):
    tr = make_trace(**kw)
    return U.FigureSpec(plot_id, "title", (U.PanelSpec((U.LineSpec(tr),), ylabel="y"),), xlabel="time")
