"""Shared helpers of the A1b_view tests (no test here): worlds (store + controller + the three scope panels), value choosers, small oracles. SYNTHETIC."""
import dataclasses
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_b as TB  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_b as V  # noqa: E402

SHOTS = HERE.parent / "build_lab" / "A1b_view" / "screens"


class World:
    """store + controller (manual debouncer: `settle()` runs the pending automatic updates, exactly what the quiet window would) + runner + the three panels."""

    def __init__(self, scale="scaled_educational", state=None, mode=None, shared_cache=False, lazy=True, blocks=V.BLOCKS_B, start=True):
        st = state if state is not None else L.default_state(scale)
        if mode is not None:
            st = dataclasses.replace(st, mode=mode)
        self.store = L.LabStore(st)
        self.ctrl = U.LabController(self.store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
        self.runner = C.ChainRunner(cache=self.store.cache) if shared_cache else C.ChainRunner()
        self.panels = V.make_panels(self.ctrl, self.runner, lazy=lazy, blocks=blocks, include_mode=False)
        if start:
            self.ctrl.start()

    @property
    def state(self):
        return self.store.state

    def settle(self):
        self.ctrl.debouncer.flush()

    def reset(self, mode="integrated"):
        """Back to the default scene of the scale (cache hits make this cheap) and to the default display options."""
        if self.store.state.mode != mode:
            self.store.set("mode", mode)
        self.ctrl.reset()
        self.settle()
        for p in self.panels.values():
            for pp in p.plots.values():
                for name, spec in ((r.name, r.spec) for r in pp.option_rows.values()):
                    if pp.options[name] != spec.default:
                        pp.set_option(name, spec.default)
        self.settle()

    def status(self):
        return {b: self.ctrl.block_status(b) for b in V.BLOCKS_B if b in self.panels}


def fresh_value(row, state):
    """A different, VALID widget value for the control `row` (validity decided by lab_core itself, never by this helper), or None when no alternative is accepted."""
    spec = row.spec
    cur = L.get_field(state, spec.path)
    cands = []
    if spec.kind == "toggle":
        cands = [not cur]
    elif spec.kind == "choice":
        cands = [c for c in spec.choices if c != cur]
    elif spec.kind == "text":
        cands = [str(cur) + "x"]
    elif spec.kind == "int":
        cands = [int(cur or 0) + 1, int(cur or 0) + 7]
    else:
        c0 = 0.0 if cur is None else float(cur)
        cands = [c0 * 1.1 + 1e-3 * (spec.scale if spec.scale else 1.0), c0 * 0.9, c0 * 1.5, c0 * 0.5]
        if spec.lo is not None:
            cands.append(float(spec.lo) + 0.25 * ((float(spec.hi) if spec.hi is not None and spec.hi < 1e6 else c0 + 1.0) - float(spec.lo)))
    for c in cands:
        if spec.kind == "float":
            c = U.clean_float(c)
        try:
            new = L.set_field(state, spec.path, c)
        except (L.LabRefusal, ValueError):
            continue
        if L.get_field(new, spec.path) != cur:
            return c
    return None


def widget_value_for(row, state_value):
    return row.to_widget(state_value)


def table_rows(html_text):
    """{name: displayed value text} of the derived table html."""
    out = {}
    for m in re.finditer(r'<tr class="lab-derived-row" data-name="([^"]*)"><td[^>]*><code>[^<]*</code></td><td[^>]*><b>(.*?)</b></td>', html_text):
        import html
        out[html.unescape(m.group(1))] = html.unescape(m.group(2))
    return out
