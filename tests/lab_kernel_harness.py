"""Kernel test harness of the FMCW EduSim laboratory UI (Phase A / A0b). SYNTHETIC. Not a test file.

`KernelSession` starts a REAL python3 kernel of this venv through jupyter_client, executes code in it and collects stdout / stderr / display data / errors. Widgets live in the
kernel, so the widget-driving helpers are small functions that this module installs INTO the kernel (`KERNEL_HELPERS`): find a widget by its lab tag (`lab_ui.tag`) or by its
description, set `.value`, call `Button.click()`, wait until the controller is idle, read Output text, Image bytes and labels back as JSON.

This verifies the KERNEL-SIDE behaviour of the widgets (callbacks, state, debounce, stale logic). The rendered frontend is covered by tests/lab_browser_harness.py.

Output widgets: what is printed / displayed inside `with out:` is part of that execution's stdout / display data (a frontend would route it into the widget by msg_id; the widget's own\n`outputs` trait is only filled by a frontend), so `ExecResult.stdout` / `.displays` is the read-back for Output content.\n\nAlso holds the minimal NB-LAB-like DEMO (`DEMO_CELLS`) that the kernel tests and the browser test both run: it uses only lab_ui + fmcwsim (waveform, wave_spectrum,
motion_target) and exercises one slider, one dropdown, one checkbox, one Run button (block B2 is declared 'run' class), the target table, the stale indicator, the zoom and the
cursor readout. Run `python tests/lab_kernel_harness.py` for the tiny example.
"""
from __future__ import annotations

import json
import queue
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

MARK = "@@LABJSON@@"


def py_literal(v) -> str:
    """Python source of `v` for the kernel: like repr, but numpy scalars become plain numbers and non-finite floats become float('nan') / float('inf') (repr gives 'nan' / 'inf',
    which is a NameError in the kernel); lists / tuples / dicts are converted element by element."""
    import math
    if isinstance(v, bool) or v is None or isinstance(v, (str, bytes, int)):
        return repr(v)
    if hasattr(v, "item") and hasattr(v, "dtype") and getattr(v, "ndim", 1) == 0:      # numpy scalar
        return py_literal(v.item())
    if isinstance(v, float):
        return repr(v) if math.isfinite(v) else f"float({str(v)!r})"
    if isinstance(v, complex):
        return f"complex({py_literal(v.real)}, {py_literal(v.imag)})"
    if isinstance(v, list):
        return "[" + ", ".join(py_literal(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(py_literal(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{py_literal(k)}: {py_literal(x)}" for k, x in v.items()) + "}"
    if hasattr(v, "tolist"):
        return py_literal(v.tolist())
    return repr(v)


# ====================================================================================================== code installed in the kernel
KERNEL_HELPERS = r'''
import json as _json, hashlib as _hashlib, re as _re
def _h_root():
    g = globals()
    return g.get("ROOT")
def _h_all():
    from fmcwsim import lab_ui as _U
    seen = {}
    c = globals().get("CTRL")
    if c is not None:
        seen.update(c._tags)
    r = _h_root()
    if r is not None:
        for w in _U.walk(r):
            t = getattr(w, "_lab_tag", None)
            if t:
                seen.setdefault(t, w)
    return seen
def _h_find(tag=None, description=None):
    if tag is not None:
        w = _h_all().get(tag)
        if w is None:
            raise KeyError("no widget with tag %r (known: %s)" % (tag, sorted(_h_all())[:60]))
        return w
    from fmcwsim import lab_ui as _U
    for w in _U.walk(_h_root()):
        if getattr(w, "description", None) == description:
            return w
    raise KeyError("no widget with description %r" % (description,))
def _h_plain(html):
    return _re.sub(r"\s+", " ", _re.sub(r"<[^>]+>", " ", html or "")).strip()
def _h_info(w):
    d = {"type": type(w).__name__, "tag": getattr(w, "_lab_tag", None)}
    for k in ("value", "description", "disabled", "options", "min", "max", "button_style"):
        if k in w.trait_names():
            v = getattr(w, k)
            if isinstance(v, (bytes, bytearray)):
                d["value_len"] = len(v); d["value_sha256"] = _hashlib.sha256(bytes(v)).hexdigest()
            else:
                d[k] = v
    if type(w).__name__ in ("HTML", "HTMLMath"):
        d["text"] = _h_plain(w.value)
    return d
def _h_default(o):
    """json default: numpy scalars / arrays and sets are real values (numpy integers used to come back as the STRING '5')."""
    import numpy as _np
    if isinstance(o, _np.bool_):
        return bool(o)
    if isinstance(o, _np.integer):
        return int(o)
    if isinstance(o, _np.floating):
        return float(o)
    if isinstance(o, (complex, _np.complexfloating)):
        return [float(o.real), float(o.imag)]
    if isinstance(o, _np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=repr)
    if hasattr(o, "keys") and hasattr(o, "__getitem__"):         # a read-only mapping view (CTRL.errors / CTRL.refused_runtime) is its dict, not its repr string
        return {str(k): o[k] for k in o.keys()}
    return str(o)
def _h_emit(obj):
    print("@@LABJSON@@" + _json.dumps(obj, default=_h_default))
_H_RAILED = ("FloatSlider", "IntSlider", "FloatLogSlider", "IntRangeSlider", "FloatRangeSlider", "BoundedFloatText", "BoundedIntText")
def _h_frontend_check(w, tag, value):
    """What a frontend user cannot do: change a DISABLED widget, or drag a slider beyond its rail (a kernel-side `.value =` does either silently / clamps)."""
    if getattr(w, "disabled", False):
        raise RuntimeError("widget %r is disabled: a frontend user cannot change it" % (tag,))
    n = type(w).__name__
    if n in _H_RAILED:
        vals = list(value) if isinstance(value, (list, tuple)) else [value]
        lo, hi = (w.base ** w.min, w.base ** w.max) if n == "FloatLogSlider" else (w.min, w.max)
        for v in vals:
            if not (lo <= v <= hi):
                raise ValueError("%r is outside the rail [%r, %r] of %r: a frontend user cannot set it" % (v, lo, hi, tag))
def _h_set(tag, value, respect_disabled=False):
    w = _h_find(tag=tag)
    if respect_disabled:
        _h_frontend_check(w, tag, value)
    if isinstance(value, list) and "value" in w.trait_names() and isinstance(w.value, tuple):
        value = tuple(value)
    w.value = value
def _h_click(tag, respect_disabled=False):
    w = _h_find(tag=tag)
    if respect_disabled and getattr(w, "disabled", False):
        raise RuntimeError("button %r is disabled: a frontend user cannot click it" % (tag,))
    w.click()
def _h_idle():
    c = globals().get("CTRL")
    if c is None:
        raise RuntimeError("no controller named CTRL in the kernel: there is nothing to wait for (wait_idle would have returned at once and hidden the mistake)")
    return bool(c.idle())
'''


# ====================================================================================================== session
@dataclass
class ExecResult:
    stdout: str = ""
    stderr: str = ""
    displays: list = field(default_factory=list)       # mimebundles of display_data / execute_result
    error: dict | None = None                          # {'ename','evalue','traceback'}
    status: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None and self.status == "ok"

    @property
    def widget_views(self) -> list:
        """The display messages of this execution that carry a widget VIEW (application/vnd.jupyter.widget-view+json): each one is a copy of the widget in the frontend."""
        return [d for d in self.displays if "application/vnd.jupyter.widget-view+json" in d]

    def json(self):
        """The last @@LABJSON@@ line printed by the code (see `_h_emit`), parsed."""
        for line in reversed(self.stdout.splitlines()):
            if line.startswith(MARK):
                return json.loads(line[len(MARK):])
        raise AssertionError("no JSON marker in the output of the kernel code:\n" + self.stdout + "\n" + self.stderr)


class KernelSession:
    """A real python3 kernel (the venv's ipykernel) driven through jupyter_client. Use as a context manager. `startup_timeout` seconds to become ready."""

    def __init__(self, cwd: Path | str = REPO, startup_timeout: float = 90.0):
        from jupyter_client.manager import KernelManager
        self.cwd = str(cwd)
        self.km = KernelManager(kernel_name="python3")
        self.kc = None
        self.startup_timeout = startup_timeout
        self.log = []
        self.orphans = []            # stderr / error iopub messages NOT parented to the execution being read (an async callback: a debounced call, an observer fired from a comm message)

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> "KernelSession":
        self.km.start_kernel(cwd=self.cwd)
        self.kc = self.km.client()
        self.kc.start_channels()
        self.kc.wait_for_ready(timeout=self.startup_timeout)
        r = self.execute("import sys; sys.path.insert(0, %r)" % str(REPO))
        assert r.ok, r.error
        r = self.execute(KERNEL_HELPERS)
        assert r.ok, r.error
        return self

    def shutdown(self):
        try:
            if self.kc is not None:
                self.kc.stop_channels()
        finally:
            try:
                self.km.shutdown_kernel(now=True)
            finally:
                try:
                    self.km.cleanup_resources()
                except Exception:                      # pragma: no cover
                    pass

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None and self.kc is not None:
                self.drain_iopub()
        finally:
            self.shutdown()
        if exc_type is None and self.orphans:                  # an async callback failed and nobody took the record (take_orphans): the test must not pass silently
            raise AssertionError("an asynchronous callback of the kernel wrote to stderr / raised:\n" + "\n---\n".join(o.get("traceback") or o.get("text", "") for o in self.orphans))

    @property
    def pid(self):
        prov = getattr(self.km, "provisioner", None)
        return getattr(getattr(prov, "process", None), "pid", None)

    # ---------------------------------------------------------------- execution
    def execute(self, code: str, timeout: float = 120.0, allow_error: bool = True) -> ExecResult:
        t0 = time.time()
        msg_id = self.kc.execute(code, store_history=False, allow_stdin=False)
        res = ExecResult()
        deadline = t0 + timeout
        while True:
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(f"kernel execution did not finish in {timeout} s:\n{code[:300]}")
            try:
                msg = self.kc.get_iopub_msg(timeout=min(left, 5.0))
            except queue.Empty:
                continue
            if msg["parent_header"].get("msg_id") != msg_id:
                self._note_orphan(msg)
                continue
            t, c = msg["msg_type"], msg["content"]
            if t == "stream":
                if c["name"] == "stdout":
                    res.stdout += c["text"]
                else:
                    res.stderr += c["text"]
            elif t in ("display_data", "execute_result"):
                res.displays.append(c.get("data", {}))
            elif t == "error":
                res.error = {"ename": c["ename"], "evalue": c["evalue"], "traceback": "\n".join(c["traceback"])}
            elif t == "status" and c["execution_state"] == "idle":
                break
        rep = self.kc.get_shell_msg(timeout=30)
        res.status = rep["content"].get("status", "")
        res.seconds = time.time() - t0
        self.log.append((code[:80], res.status))
        if res.error is not None and not allow_error:
            raise AssertionError(f"kernel error {res.error['ename']}: {res.error['evalue']}\n{res.error['traceback']}")
        return res

    def _note_orphan(self, msg) -> None:
        """Record an iopub message that does not belong to the execution being read when it is an error or stderr text: an exception raised by an ASYNC callback is otherwise invisible
        (review ui-A0b-R-05). Other foreign traffic (status, comm, stdout of an async print, display data) is not an error and is ignored."""
        t, c = msg["msg_type"], msg["content"]
        if t == "error":
            self.orphans.append({"kind": "error", "ename": c.get("ename", ""), "evalue": c.get("evalue", ""), "traceback": "\n".join(c.get("traceback", ()))})
        elif t == "stream" and c.get("name") == "stderr" and c.get("text", "").strip():
            self.orphans.append({"kind": "stderr", "text": c["text"]})

    def drain_iopub(self, wait: float = 0.05) -> list:
        """Read the iopub messages that are pending between executions (what an async callback printed) and record the orphans; returns the orphans recorded so far."""
        while True:
            try:
                msg = self.kc.get_iopub_msg(timeout=wait)
            except queue.Empty:
                break
            self._note_orphan(msg)
        return list(self.orphans)

    def take_orphans(self) -> list:
        """The orphan stderr / error records collected so far (after draining the channel); the list is cleared. A test that provokes one on purpose takes it."""
        self.drain_iopub()
        out, self.orphans = list(self.orphans), []
        return out

    def assert_no_orphans(self) -> None:
        self.drain_iopub()
        if self.orphans:
            raise AssertionError("an asynchronous callback of the kernel wrote to stderr / raised (no execution request owns it):\n" + "\n---\n".join(
                o.get("traceback") or o.get("text", "") for o in self.orphans))

    def run(self, code: str, timeout: float = 120.0) -> ExecResult:
        """execute() that raises on a kernel error (the usual call in tests)."""
        return self.execute(code, timeout=timeout, allow_error=False)

    def eval_json(self, expr: str, timeout: float = 120.0):
        """Evaluate a Python expression in the kernel and return its JSON-serializable value."""
        return self.run(f"_h_emit({expr})", timeout).json()

    # ---------------------------------------------------------------- widget driving (the widgets live in the kernel)
    def tags(self) -> list:
        return self.eval_json("sorted(_h_all())")

    def info(self, tag: str) -> dict:
        return self.eval_json(f"_h_info(_h_find(tag={tag!r}))")

    def find_by_description(self, description: str) -> dict:
        return self.eval_json(f"_h_info(_h_find(description={description!r}))")

    def get(self, tag: str, attr: str = "value"):
        return self.eval_json(f"getattr(_h_find(tag={tag!r}), {attr!r})")

    def set_value(self, tag: str, value, *, respect_disabled: bool = False):
        """Set a widget's .value (the observers run synchronously in the kernel, exactly as for a frontend change). The value is sent as a Python LITERAL that also covers
        NaN / +-inf (their repr is not valid code) and numpy scalars. respect_disabled=True behaves like a frontend user: a DISABLED widget and a value beyond a slider's rail
        raise (AssertionError carrying the kernel's message) instead of being accepted / silently clamped."""
        self.run(f"_h_set({tag!r}, {py_literal(value)}, respect_disabled={bool(respect_disabled)!r})")

    def click(self, tag: str, *, respect_disabled: bool = False):
        self.run(f"_h_click({tag!r}, respect_disabled={bool(respect_disabled)!r})")

    def text(self, tag: str) -> str:
        """The plain text of an HTML / HTMLMath widget (tags stripped)."""
        return self.eval_json(f"_h_plain(_h_find(tag={tag!r}).value)")

    def image(self, tag: str, save_to: Path | str | None = None) -> dict:
        """{'n_bytes','sha256'} of an Image widget's bytes (optionally saved to a PNG file)."""
        d = self.eval_json(f"(lambda w: {{'n_bytes': len(w.value), 'sha256': _hashlib.sha256(bytes(w.value)).hexdigest()}})(_h_find(tag={tag!r}))")
        if save_to is not None:
            import base64
            b64 = self.eval_json(f"__import__('base64').b64encode(bytes(_h_find(tag={tag!r}).value)).decode()")
            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
            Path(save_to).write_bytes(base64.b64decode(b64))
        return d

    def wait_idle(self, timeout: float = 60.0, poll: float = 0.05, check_orphans: bool = True):
        """Poll the kernel until the controller has no pending debounced update and no running computation. (A `time.sleep` INSIDE a cell would block the kernel's event loop,
        so the waiting is done here, between separate executions.) With `check_orphans` (default) an exception / stderr text of an ASYNC callback seen meanwhile (debounced calls,
        observers fired by comm messages: no execution request owns them) raises AssertionError: requirement 'no exception in a callback' is checked here, review ui-A0b-R-05."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.eval_json("_h_idle()"):                    # raises (RuntimeError in the kernel -> AssertionError here) when the kernel has no CTRL
                if check_orphans:
                    self.assert_no_orphans()
                return time.time() - t0
            time.sleep(poll)
        raise TimeoutError("the controller did not become idle")


# ====================================================================================================== the demo (shared with the browser harness)
DEMO_SETUP = r'''
import sys
sys.path.insert(0, r"@REPO@")
import numpy as np
import ipywidgets as W
from fmcwsim import lab_core as L, lab_ui as U
ENV = U.guard_setup()
'''

DEMO_BUILD = r'''
import threading
from fmcwsim import waveform as WF, wave_spectrum as WS, motion_target as MT
CALLS = {"B1": 0, "B2": 0, "B4": 0}
THREADS = {"cell": threading.get_ident(), "compute": []}

def _chirp(g):
    if g.kind not in ("sawtooth", "triangle"):
        raise L.LabRefusal("generator.kind", "this demo block draws the chirp laws only (sawtooth / triangle)")
    return WF.make_waveform(WF.ChirpConfig(g.f0_hz, g.bandwidth_hz, g.chirp_s, g.idle_s if g.kind == "sawtooth" else 0.0, g.kind, g.k_v_hz_per_v, g.v0_v))

def compute_b1(state):
    CALLS["B1"] += 1
    THREADS["compute"].append(threading.get_ident())
    g = state.generator
    w = _chirp(g)
    t = WF.time_axis(2.0 * g.t_rep_s, 4000.0 / (2.0 * g.t_rep_s))
    f = WF.inst_frequency(t, w.cfg)
    return {"f": L.Trace("f_inst", t, f, "s", "Hz", block="B1")}

def compute_b2(state):
    CALLS["B2"] += 1
    g = state.generator
    w = _chirp(g)
    sp = WS.signal_spectrum(w, 4.0 * g.bandwidth_hz, representation="baseband", n_samples=4096, window=g.spectrum_window)
    return {"s": L.Trace("S(f)", sp.freq_rel_hz, sp.amplitude_spectrum_v, "Hz", "V", block="B2")}

def compute_b4(state):
    CALLS["B4"] += 1
    traces = {}
    t = np.linspace(0.0, 10.0, 2001)
    for tg in state.targets.enabled:
        if tg.motion == "oscillating":
            tr = MT.SinusoidalTrajectory(tg.range_m, tg.osc_amplitude_m, tg.osc_frequency_hz, tg.osc_phase_rad)
        elif tg.motion == "constant_velocity":
            tr = MT.ConstantVelocityTrajectory(tg.range_m, tg.velocity_mps)
        else:
            tr = MT.StaticTrajectory(tg.range_m)
        traces[tg.id] = L.Trace("R(t) " + tg.id, t, tr.range(t), "s", "m", block="B4")
    return {"R": traces}

def _fig(pid, title, trace, block, **kw):
    return U.FigureSpec(pid, title, (U.PanelSpec((U.LineSpec(trace, **kw),)),), xlabel="x", block=block)

STORE = L.LabStore(L.default_state("lab_class_example"))
DEMO_COST = {"B1": ("auto", 0.05), "B2": ("run", 1.2), "B4": ("auto", 0.05)}      # the demo DECLARES its own classes (the demo computes are trivial); real apps use lab_core's
CTRL = U.LabController(STORE, cost_class_fn=lambda b, s: DEMO_COST[b][0] if b in DEMO_COST else L.cost_class(b, s),
                       cost_estimate_fn=lambda b, s: DEMO_COST[b][1] if b in DEMO_COST else L.cost_estimate_s(b, s), debounce_s=0.3)
V1 = U.FigureView(name="b1", block="B1", controller=CTRL)
V2 = U.FigureView(name="b2", block="B2", controller=CTRL)
V4 = U.FigureView(name="b4", block="B4", controller=CTRL)
CTRL.register_block("B1", compute_b1, lambda res, st: V1.set_spec(U.FigureSpec("demo.b1", "Instantaneous frequency (VCO law)", (U.PanelSpec((U.LineSpec(res["f"]),), ylabel="f"),), xlabel="time", block="B1")))
CTRL.register_block("B2", compute_b2, lambda res, st: V2.set_spec(U.FigureSpec("demo.b2", "Baseband spectrum", (U.PanelSpec((U.LineSpec(res["s"], transform="db20"),), ylabel="|S|"),), xlabel="frequency", block="B2")))
CTRL.register_block("B4", compute_b4, lambda res, st: V4.set_spec(U.FigureSpec("demo.b4", "Target range", (U.PanelSpec(tuple(U.LineSpec(t) for t in res["R"].values()), ylabel="R"),), xlabel="time", block="B4")))

DEMO_TEXT = U.ScopeText(
    scope_id="demo", block="B1", title="Demo scope", objective="See how a ramp parameter changes the VCO law and the spectrum.", question="How does the bandwidth change the slope?",
    equations=(U.Equation("Chirp slope", r"S = \frac{B}{T_c}", "B swept bandwidth, T_c ramp time"),),
    derivations=(U.Derivation("Slope", r"The instantaneous frequency is $f(t) = f_0 + S t$ inside one ramp."),),
    units=(U.UnitRow("B", "swept bandwidth", "Hz"),), assumptions=("ideal linear VCO",), validity=("one ramp",),
    correspondence=(U.Correspondence("NB-A", "chirp section", ("waveform.inst_frequency",)),), interpretation=("a larger B steepens the ramp",), limitations=("demo only",),
    references=(U.Reference("Author", "Radar book", "Publisher", "10-12", "paraphrase of the supported statement"),),
    plots=(U.PlotText("demo.b1", "VCO law", "What is f(t)?", "x: time [s], y: frequency [Hz]", "single trace", "analytic law of waveform.inst_frequency", "linear ramps", "no numerical artifact: an analytic law", "valid: slope; unsupported: phase noise"),))
EXPL = U.plot_explanation(DEMO_TEXT.plot("demo.b1"))
HEADER = U.scope_header(DEMO_TEXT)

bw = CTRL.make_control("generator.bandwidth_hz", widget="slider", slider=(100.0, 900.0, 5.0))
kind = CTRL.make_control("generator.kind")
chk = CTRL.make_control("targets[t1].enabled")
chirp = CTRL.make_control("generator.chirp_s")
mode = CTRL.make_control("mode")
bars = [CTRL.block_bar(b) for b in ("B1", "B2", "B4")]
targets = U.TargetTable(CTRL)
controls = W.VBox([mode.box, bw.box, kind.box, chirp.box, chk.box, CTRL.reset_button(), CTRL.message])
ROOT = W.VBox([HEADER, controls, bars[0].widget, V1.widget, EXPL, bars[1].widget, V2.widget, targets.widget, bars[2].widget, V4.widget])
CTRL.start()
'''

DEMO_SHOW = r'''
U.show(ROOT, report=ENV)
'''


def demo_cells() -> list:
    """The code cells of the demo notebook (strings)."""
    return [DEMO_SETUP.replace("@REPO@", str(REPO)), DEMO_BUILD, DEMO_SHOW]


def start_demo(session: KernelSession) -> None:
    """Run the demo cells in `session` (widgets are created in the kernel; nothing is displayed)."""
    session.run(demo_cells()[0])
    session.run(DEMO_BUILD, timeout=180)


# ====================================================================================================== tiny example
def _example():
    with KernelSession() as ks:
        ks.run("import ipywidgets as W\nROOT = W.VBox([W.FloatText(value=1.5, description='gain')])\nROOT.children[0].add_class('x')\nROOT.children[0]._lab_tag = 'gain'\nTOTAL = []")
        ks.run("ROOT.children[0].observe(lambda ch: TOTAL.append(ch['new']), names='value')")
        ks.set_value("gain", 2.5)
        print("tags:", ks.tags(), "| value:", ks.get("gain"), "| callbacks:", ks.eval_json("TOTAL"))


if __name__ == "__main__":
    _example()
