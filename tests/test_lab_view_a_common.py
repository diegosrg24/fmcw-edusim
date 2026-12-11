"""Shared helpers of the A1a_view tests (no test here): worlds (store + controller + the three scope panels), value choosers, small oracles. SYNTHETIC."""
import dataclasses
import html
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as CA  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as V  # noqa: E402

SHOTS = HERE.parent / "build_lab" / "A1a_view" / "screens"
BLOCK_OF = {"scope1_generation": "B1", "scope2_tx": "B2", "scope3_propagation": "B3"}


class World:
    """store + controller (manual debouncer: `settle()` runs the pending automatic updates, exactly what the quiet window would) + runner + the three panels."""

    def __init__(self, scale="scaled_educational", state=None, mode=None, lazy=False, blocks=V.BLOCKS_A, start=True, refusal_mode="flag"):
        st = state if state is not None else L.default_state(scale)
        if mode is not None:
            st = dataclasses.replace(st, mode=mode)
        self.store = L.LabStore(st)
        self.ctrl = U.LabController(self.store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry(), refusal_mode=refusal_mode)
        self.runner = C.ChainRunner()
        self.panels = V.make_panels(self.ctrl, self.runner, lazy=lazy, blocks=blocks)
        if start:
            self.ctrl.start()
            self.settle()

    @property
    def state(self):
        return self.store.state

    def settle(self):
        self.ctrl.debouncer.flush()

    def reset(self, mode="integrated", state=None):
        """Back to the default scene of the scale (cache hits make this cheap) and to the default display options."""
        if self.store.state.mode != mode:
            self.store.set("mode", mode)
        if state is not None:
            self.store.replace(dataclasses.replace(state, mode=mode))
        else:
            self.ctrl.reset()
        self.settle()
        for p in self.panels.values():
            for pp in p.plots.values():
                pp.reset_options()
        self.settle()

    def status(self):
        return {b: self.ctrl.block_status(b) for b in self.panels}

    def plot_status(self):
        return {pid: pp.status_name for p in self.panels.values() for pid, pp in p.plots.items()}

    def pngs(self):
        """{plot_id: sha256 of the displayed PNG ('' when the plot has no figure)}."""
        return {pid: (pp.view.png_sha256 if (pp.view is not None and pp.view.spec is not None) else "") for p in self.panels.values() for pid, pp in p.plots.items()}

    def derived_texts(self):
        return {b: dict(V.table_values(p.derived_widget.value)) for b, p in self.panels.items()}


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


def plain(html_text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", html_text or ""))).strip()


def parse_eng(text: str, unit: str) -> float:
    """'2.1475 GHz' with unit 'Hz' -> 2.1475e9, '1.5 m' with unit 'm' -> 1.5, '-3.2 mV' with unit 'V' -> -3.2e-3 (the inverse of lab_ui.eng_format: the SI prefix is whatever
    stands in front of the unit)."""
    m = re.match(r"^\s*(-?[0-9.]+(?:e[+-]?[0-9]+)?)\s*(\S*)\s*$", text)
    assert m, text
    rest = m.group(2)
    pre = {"y": -24, "z": -21, "a": -18, "f": -15, "p": -12, "n": -9, "µ": -6, "m": -3, "": 0, "k": 3, "M": 6, "G": 9, "T": 12, "P": 15}
    if unit and rest.endswith(unit):
        rest = rest[:-len(unit)]
    assert rest in pre, (text, unit)
    return float(m.group(1)) * 10.0 ** pre[rest]


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)
