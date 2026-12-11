"""Shared helpers of the A2a tests (no test here): the app worlds (manual debouncer: `settle()` runs the pending automatic updates exactly as the quiet window would), a
synthetic registry for the oscilloscope rules, an INDEPENDENT oracle runner, small parsers. SYNTHETIC."""
import dataclasses
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import lab_app as A  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_oscilloscope as O  # noqa: E402
from fmcwsim import lab_session as S  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

SHOTS = HERE.parent / "build_lab" / "A2a" / "screens"
BUILD = HERE.parent / "build_lab" / "A2a"


def make_app(preset=None, scale="scaled_educational", mode=None, blocks=L.BLOCKS, start=True, **kw) -> A.LabApp:
    kw.setdefault("backend", "manual")
    kw.setdefault("debounce_s", 0.0)
    app = A.LabApp(preset=preset, scale=scale, mode=mode, blocks=blocks, **kw)
    tap(app)
    if start:
        app.start()
        app.settle()
    return app


def tap(app):
    """Keep EVERY controller event in `app.all_events` (the controller itself keeps only the last 500)."""
    app.all_events = []
    orig = app.ctrl.log

    def log(kind, *info):
        app.all_events.append((kind,) + info)
        return orig(kind, *info)
    app.ctrl.log = log
    return app


def reset_app(app, mode="integrated", preset=None, scale="scaled_educational"):
    """Back to the default scene of `scale` (or to `preset`), in `mode`, the oscilloscope selection cleared, every block computed, no pending update (cache hits make this cheap)."""
    app.osc.reset()
    target = (L.preset_state(preset) if preset else L.default_state(scale)).with_mode(mode)
    if app.store.state != target:
        app.store.replace(target)
    app.settle()
    app.ctrl.run()
    app.settle()
    return app


def cold(app):
    """Forget every cached result (the store cache, the runner caches): the next load of a configuration computes it from nothing (NOT_COMPUTED until computed)."""
    app.ctrl.cache.clear()
    app.runner.cache.clear()
    app.runner._iso.clear()
    app.ctrl._failed.clear()
    return app


def is_preview(app, entry) -> bool:
    """ORACLE (independent of lab_app._is_theory_preview / RegistryWatch): the scope panel's own `PlotData.theory_preview` of the plot that drew the registered trace."""
    panel = app.panels.get(entry.block)
    slot = getattr(panel, "slots", {}).get((entry.plot_id or entry.source).split("#")[0]) if panel is not None else None
    return bool(slot is not None and slot.plot is not None and slot.plot.theory_preview)


def expected_name(app, entry, transform="as_displayed") -> str:
    """The stored name of a registered trace: `O.trace_name` with the preview flag read from the panel (the name of a THEORY PREVIEW ends with ' (theory preview)')."""
    return O.trace_name(entry, transform, preview=is_preview(app, entry))


def sha(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()


def block_array_hashes(bo) -> dict:
    return {k: sha(v) for k, v in bo.arrays.items()}


def oracle_run(state, upto="B9"):
    """An INDEPENDENT run of the chain (fresh runner, own cache) of `state`: {block: BlockOut}."""
    return dict(C.ChainRunner().run(state, upto, explicit=True, with_truth=False).blocks)


def plain(html_text) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html_text or "")).strip()


def rel(a, b) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def fake_spec(plot_id, block, traces, *, planes=False, transform="real", title=None, labels=None):
    """A FigureSpec of `traces` (lab_core.Trace) for the synthetic registry tests."""
    lines = tuple(U.LineSpec(t, label=(labels[i] if labels else t.name), transform=transform, plane=planes) for i, t in enumerate(traces))
    return U.FigureSpec(plot_id, title or plot_id, (U.PanelSpec(lines, equal_axis=planes),), xlabel="x", block=block)


def tr(name, x, y, xu="s", yu="V", block="B1", kind="deterministic_value"):
    return L.Trace(name, np.asarray(x, float), y, xu, yu, block, kind)


class SynthWorld:
    """A registry with hand-made traces (no scope panels): used to test the oscilloscope RULES (domains, units, normalisation, stale, missing) against closed forms."""

    def __init__(self):
        self.registry = U.TraceRegistry()
        self.state = L.default_state("scaled_educational")
        self.block_status = {b: "CURRENT" for b in L.BLOCKS}
        self.t = np.linspace(0.0, 1.0e-2, 501)
        self.f = np.linspace(0.0, 2.0e3, 401)
        self.v1 = tr("v1", self.t, 0.5 * np.sin(2 * np.pi * 300.0 * self.t), "s", "V", "B6")
        self.v2 = tr("v2", self.t, 2.0 * np.cos(2 * np.pi * 150.0 * self.t), "s", "V", "B8")
        self.fr = tr("fr", self.t, 1000.0 + 4.0e5 * self.t, "s", "Hz", "B1")
        self.sp = tr("sp", self.f, np.abs(np.sin(self.f / 300.0)) + 0.1, "Hz", "V", "B8")
        self.iq = tr("iq", self.t, 0.3 * np.exp(2j * np.pi * 200.0 * self.t), "s", "V", "B6")
        self.pos = tr("pos", np.arange(5.0), np.array([0, 1 + 1j, 2 + 0j, 3 - 1j, 4 + 2j]), "1", "m", "B4")
        self.reg = self.registry
        self.reg.publish("fig.v1", fake_spec("fig.v1", "B6", [self.v1]))
        self.reg.publish("fig.v2", fake_spec("fig.v2", "B8", [self.v2]))
        self.reg.publish("fig.fr", fake_spec("fig.fr", "B1", [self.fr]))
        self.reg.publish("fig.sp", fake_spec("fig.sp", "B8", [self.sp]))
        self.reg.publish("fig.iq", fake_spec("fig.iq", "B6", [self.iq], transform="real"))
        self.reg.publish("fig.plane", fake_spec("fig.plane", "B6", [self.iq], planes=True, labels=["iq plane"]))
        self.reg.publish("fig.pos", fake_spec("fig.pos", "B4", [self.pos], planes=True))
        self.osc = O.Oscilloscope(self.registry, lambda: self.state, lambda b: self.block_status[b])

    def key(self, source, label):
        return f"{source}/{label}"
