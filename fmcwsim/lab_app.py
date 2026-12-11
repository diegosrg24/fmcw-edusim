"""Phase A / A2a - the SHELL of the FMCW EduSim laboratory (fmcwsim/lab_app.py). SYNTHETIC.

NO scientific computation lives here. `LabApp` joins the nine scope panels (lab_view_a: scopes 1-3, lab_view_b: scopes 4-6, lab_view_c: scopes 7-9) on ONE `lab_core.LabStore`, ONE
`lab_ui.LabController` (debounce, Run buttons, block status), ONE `lab_chain.ChainRunner` and ONE `lab_ui.TraceRegistry`, and adds what only the whole can do:

* NAVIGATION: a Tab with the nine scopes, the comparative OSCILLOSCOPE (lab_oscilloscope) and the EXPERIMENTS tab (lab_session). Only the figures of the scope on screen are painted
  (`LabController.scope_tabs` with the panels adopted), so the cost of an edit scales with what is shown.
* ONE SHARED STATE and ONE target editor (the one of scope 4): a control that two scopes show (`tx.a_in_v`, the target rows of scopes 2, 3 and 4, `mixer.noise_seed`, `record.*`) is kept
  in step in every scope by `sync_shared_controls` (a widget another panel replaced in the controller's registry would otherwise show a value the state no longer has).
* MODE: the isolated / integrated switch (`ctl:mode`), a one-sentence explanation of the current mode, and `lab_core.invalidated_blocks` shown after every change.
* DEPENDENCY-AWARE RECOMPUTATION is the controller's: a change moves the hashes of the blocks it reaches (`lab_core.changed_blocks`); those of cost class 'auto' are recomputed after the
  debounce, in chain order, through ONE shared runner (the cache makes the upstream part of each block free); those of class 'run' show STALE until Run. The declared cost class and the
  estimate of every block are shown (`cost_report`) and tested.
* GLOBAL controls: Run all (stale registered blocks in chain order), Reset (default scene of the scale), preset loading, scale, and the 0.2 Hz reference experiment buttons for CW,
  sawtooth, triangle and SFCW (the researcher's oscillation case, laboratory-class scale; `REFERENCE_PRESETS`).
* STATUS STRIP: mode, scene scale, record, configuration hash, stale blocks, refusals, running blocks, the last change and the blocks it made obsolete, one chip per block.
* DEGRADATION: `show()` uses `lab_ui.show` (a message, not a blank cell, when widgets cannot be shown) after `guard_setup`.
* TRAFFIC: the build and `start()` pause 0.02 s every 8 widget messages in a real kernel (`WidgetPacer`, `resolve_pace`): the whole laboratory is about 12 000 messages, twice the default
  output limit of a local Jupyter server (review ui-A2a-R01); not in Colab, not with FMCW_LAB_NO_PACE=1, never doubled with a launch cell that paces. R02 (ui-A2b-R02): the traffic of
  every user action (state commit, deferred recomputation / redraw, Run) is bounded the same way by `LabApp._action_paced`: an unpaced 'Add target' (2 900 - 5 100 messages in about
  one second) lost widget models between the kernel and the page in 17 of 30 fresh sessions, 0 of 60 with the bound (build_lab/R02/IMPLEMENTATION_NOTES.md).
* CONSISTENCY (fix pass): a state is committed without INACTIVE engine-strict leftovers (`lab_session.canonical_inactive`: today `if_chain.period_s`), so a status is a function of the displayed
  hash and Save / Load reproduces the session (R02); the 0.2 Hz reference buttons run in INTEGRATED mode and say so (P03); the preset chooser shows '(current configuration)' unless the
  configuration IS a preset (P07 / R06); the strip names the blocks recomputed through the coupling of scopes 1-3 and why an edit made nothing obsolete (R09 / P08); a scene with no enabled
  target is refused by name in scope 3 as in scope 4 (R03).

Public API: LabApp, build_app, REFERENCE_PRESETS, APP_TAB_TITLES, MODE_NOTES, TAB_BLOCKS, WidgetPacer, resolve_pace, why_unchanged. Notes: build_lab/A2a/IMPLEMENTATION_NOTES.md.
Real Google Colab and the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING).
"""
from __future__ import annotations

import contextlib
import functools
import math
import os
import sys
import time
from types import MappingProxyType

from . import lab_chain as C
from . import lab_compute_a as CA
from . import lab_core as L
from . import lab_oscilloscope as O
from . import lab_session as S
from . import lab_ui as U
from . import lab_view_a as VA
from . import lab_view_b as VB
from . import lab_view_c as VC
from .lab_core import LabRefusal
from .lab_view_a import UI_LOCK

try:
    import ipywidgets as W
except ImportError:                                    # pragma: no cover
    W = None

LABEL = "SYNTHETIC"
APP_VERSION = "lab-app/1"
BLOCKS_A, BLOCKS_B, BLOCKS_C = VA.BLOCKS_A, VB.BLOCKS_B, ("B7", "B8", "B9")
APP_TAB_TITLES = MappingProxyType({"B1": "1 Generation", "B2": "2 Transmission", "B3": "3 Propagation", "B4": "4 Targets", "B5": "5 Reception", "B6": "6 Mixer + I/Q",
                                   "B7": "7 IF filters", "B8": "8 ADC", "B9": "9 Digital proc.", "osc": "Oscilloscope", "session": "Experiments"})        # short enough for a tab label; the panel header carries the full title
TAB_BLOCKS = MappingProxyType({"B1": ("B1",), "B2": ("B2",), "B3": ("B3",), "B4": ("B4",), "B5": ("B5",), "B6": ("B6",), "B7": ("B7",), "B8": ("B8",), "B9": ("B9",), "osc": (), "session": ()})
REFERENCE_PRESETS = MappingProxyType({"cw": "ref_cw_iq_single_lab_noif", "sawtooth": "ref_sawtooth_iq_single_lab_noif", "triangle": "ref_triangle_iq_single_lab_noif",
                                      "sfcw": "ref_sfcw_iq_single_lab_noif"})
REFERENCE_NOTE = ("the researcher's 0.2 Hz oscillation case (mean range 1.5 m, amplitude 3 mm, I/Q receiver, no IF filter) at the laboratory-class scale; the record is long, so the blocks "
                  "of the chirp / SFCW cases are cost class 'run' (the CW case is light). It is an INTEGRATED-mode experiment: the generator of the reference is the one that reaches the "
                  "estimator, whereas the isolated mode would replace it by the canonical sawtooth")
MODE_NOTES = MappingProxyType({
    "integrated": "INTEGRATED: every upstream block is yours. A change in a block makes that block and everything downstream obsolete; blocks of cost class 'auto' update by themselves, "
                  "blocks of class 'run' show STALE until Run.",
    "isolated": "ISOLATED: each block is studied with the CANONICAL standard blocks upstream of it, so a change in a block changes ONLY that block (the shared scene, the targets and the "
                "record, reach every block); the blocks downstream of it keep their own canonical upstream and do not move."})
CURRENT_CONFIGURATION = "(current configuration)"
ISOLATED_CHIP_OLD = "only this block and what follows change"
THEORY_TITLE = "Theory of this scope: equations, derivations, units, assumptions, validity, correspondence, limitations, references"      # the title lab_view_b / lab_view_c give their own theory accordion
ISOLATED_CHIP_NEW = "only this block changes (the blocks after it keep their own canonical upstream)"
PACE_BATCH, PACE_PAUSE_S = 8, 0.02            # widget messages between two pauses, and the pause: at most 8 / 0.02 s = 400 messages per second (derived), below the 1000 / s of a default server
PACE_NOTE = ("the laboratory is about 3 000 widgets (12 000 messages); the DEFAULT output limit of a local Jupyter server (1000 messages/s, 1 MB/s) drops the rest and the frontend then shows "
             "'IOPub message rate exceeded' with panels missing; the build therefore pauses 0.02 s every 8 widget messages (about 30 s once). Not used in Colab or without a kernel; "
             "set FMCW_LAB_NO_PACE=1 when the server was started with higher limits")
UNITS = MappingProxyType({"cost_estimate_s": "s (this machine, EMPIRICAL)", "elapsed_s": "s", "hash": "1 (SHA-256 hex)"})
KINDS = MappingProxyType({"status": "indicator", "configuration": "parameter (LabState)", "cost": "indicator (EMPIRICAL, machine dependent)"})
CONVENTIONS = MappingProxyType({
    "signs": L.CONVENTIONS["signs"], "oscillation": L.CONVENTIONS["oscillation"],
    "stale": "a block result is CURRENT only for exactly the displayed configuration; a stale block is flagged in the status strip and its figures carry a STALE watermark",
    "recomputation": "'auto' blocks are recomputed after a quiet window in chain order; 'run' blocks only on Run; Run all computes the stale registered blocks in chain order",
    "estimator rule": "motion estimators consume only the digitalized record; the simulated truth is drawn next to an estimate, never fed to it"})
VALIDITY_NOTE = ("SYNTHETIC. The shell routes and displays; every number comes from the compute layers (lab_compute_a / b / c) and the fmcwsim engine. Laboratory values are EXAMPLES or UNKNOWN "
                 "(only the 0.2 Hz oscillation frequency is the researcher's case); clutter is DEFERRED (REFUSED by name). Real Colab / ipywidgets 7.7.1: PENDING.")


def why_unchanged(paths, state) -> str:
    """Why an edit of `paths` moved no block hash: 'display only' (a name or an id: it never reaches the engine), 'inactive now: needs ...' (the field is ignored until its condition holds;
    the shell keeps an inactive block field at its default, so the value is not kept), or a plain statement that no hash reads it in this configuration (a disabled target, a pattern
    angle with both patterns 'none'). Never claims 'display only' for a field that is merely inactive."""
    out = []
    for p in list(paths)[:4]:
        try:
            kind, _, attr, fname, _tid = L._parse_path(p)
            if kind == "meta" or (kind == "targets" and fname is not None and L.TargetSpec.specs()[fname]["display"]):
                out.append(f"{p}: display only")
                continue
            if kind not in ("all", "shared") and fname is not None and (L.TargetSpec if kind == "targets" else L.BLOCK_CLASSES[attr]).specs()[fname]["display"]:
                out.append(f"{p}: display only")
                continue
            active, why = U._is_active(state, p)
            out.append(f"{p}: {why}" if not active else f"{p}: no block hash reads it in this configuration")
        except Exception as exc:                                    # a path the classification does not know: said, never hidden
            out.append(f"{p}: {type(exc).__name__}")
    if out and all(x.endswith(": display only") for x in out):
        return "display only"                                        # the plain wording (a name never reaches the engine)
    return "; ".join(out)


class PropagationKeyedCache(L.ResultCache):
    """A `lab_core.ResultCache` whose key is the block hash PLUS the propagation block of the state that was run (round-2 review sci-A2a-F03 / ui-A2a-R09).

    CAUSE (measured, build_lab/A2a/verify/r2_iso_pollution.py): in ISOLATED mode `lab_chain.ChainRunner` runs block b on `lab_core.canonical_state(state, b)`, which replaces every
    block UPSTREAM of b by the canonical one. B3 (propagation) is downstream of B1 and B2, so the state B2 is run on keeps the USER's `propagation`; the compute of B2 builds a motion
    scene with it (`MotionSceneConfig.delay_model`) and REFUSES `delay_model != 'exact'`, but the hash of B2 does not read propagation. The REFUSED B2 was therefore stored in the runner's
    private isolated cache under the SAME key as the canonical B2 that every block B4 ... B9 reads as its upstream, and a later request of B4 found it (B3 ... B9 NOT_EVALUATED): the
    result of a block depended on the ORDER of the requests. Keying the entries by the propagation as well gives B2-on-the-user's-propagation and B2-on-the-canonical-propagation two
    entries (the isolated cache keeps 2 per block), so no request can read the result of another configuration. Nothing else changes: with a canonical propagation the key is the hash."""

    @staticmethod
    def _key(block: str, state) -> str:
        return L.block_hash(state, block) + "|" + L._digest(state.propagation.payload())

    def put(self, block: str, state, result, *, cost_class=None, meta=None):
        if block not in L.BLOCKS:
            raise LabRefusal("block", f"unknown block {block!r}")
        h = self._key(block, state)
        e = L.CacheEntry(block, h, result, cost_class, MappingProxyType(dict(meta or {})))
        lst = [x for x in self._entries[block] if x.hash != h]
        lst.append(e)
        self._entries[block] = lst[-self._max:]
        return e

    def get(self, block: str, state):
        h = self._key(block, state)
        for e in reversed(self._entries[block]):
            if e.hash == h:
                return e
        return None


class AppChainRunner(C.ChainRunner):
    """The `lab_chain.ChainRunner` of the laboratory shell: identical results, but its isolated-mode cache is a `PropagationKeyedCache`, so `run` / `block` give the same answer for the
    same state whatever was requested before (ChainRunner itself keys that cache by the block hash only: see the class above; the lasting fix is a one-line change in lab_chain, OPEN in
    DECISIONS_PENDING). Use `app.runner` (or this class) in a notebook cell that runs blocks directly in isolated mode with a runner that is REUSED across requests: a plain
    `lab_chain.ChainRunner` reused that way (a notebook cell, or the `controller.chain_runner` that `lab_view_a / b.shared_runner` creates for a standalone panel set) is order-dependent when `propagation.delay_model != 'exact'` (see `harden_runner`, which repairs one handed to the shell)."""

    def __init__(self, cache=None):
        super().__init__(cache)
        self._iso = PropagationKeyedCache(max_per_block=2)


def harden_runner(runner) -> bool:
    """Make a PLAIN `lab_chain.ChainRunner` that is handed to the shell immune to the isolated-mode order dependence (round-3 review sci-A2a-F03): its private isolated cache is replaced
    by a `PropagationKeyedCache` (the same replacement `AppChainRunner` makes in its constructor). Returns True when it replaced the cache, False when the runner already has one or is not a
    `ChainRunner` (a duck-typed runner is left alone). Only the cache of ISOLATED results is replaced (an empty cache is merely recomputed); the integrated cache, shared with the store, is untouched.
    ROOT CAUSE, NOT FIXED HERE: `lab_chain.ChainRunner._iso` is keyed by the block hash only and the hash of B2 does not read `propagation`, so a plain ChainRunner that a notebook cell builds
    and REUSES across requests still gives order-dependent isolated results when `propagation.delay_model != 'exact'` (39 of 168 results differed in the reviewer's random-order run,
    build_lab/A2a_review/verify/r2c_f03_random_order.py). A runner built per request (`lab_compute_a._runner`, `lab_chain.run_chain`) is not affected. REUSING CALLERS (round 4): the
    standalone path `lab_view_a.shared_runner(controller)` / `lab_view_b.shared_runner(controller)` builds ONE plain ChainRunner per controller (`controller.chain_runner`) and hands it to
    every scope panel built without `runner=`; that runner is exposed unless the caller applies `harden_runner(controller.chain_runner)` (the shell does it: `LabApp` passes its own
    hardened runner into every panel group, so NB-LAB is not affected; tests/test_lab_app_round4.py). The lasting fix belongs to lab_chain / lab_core (OPEN in DECISIONS_PENDING)."""
    if isinstance(getattr(runner, "_iso", None), PropagationKeyedCache) or not isinstance(runner, C.ChainRunner):
        return False
    runner._iso = PropagationKeyedCache(max_per_block=2)
    return True


def fitted_default_state(scale: str = "scaled_educational"):
    """The DEFAULT scene of `scale` on the generator view window FITTED to its waveform (VAL ped-VAL-02; `lab_compute_a.suggest_view`: whole repetitions, f_s > 4 f_dev). The unfitted 2 GHz /
    4096-sample window covers 2e-4 of a repetition of the scaled sweep and its spectrum is one spike. Only VIEW fields change ('local': scope 1 and the TX window of scope 2; no block hash
    moves). Used by the constructor (no state, no preset), by Reset and by the scale chooser, so that 'the default scene' is ONE scene everywhere (round 6: Reset and the scale chooser had
    returned to the unfitted window). A window that cannot be fitted keeps the default view (the 'Fit the view window' button says why). A preset or an explicit state is never refitted."""
    st = L.default_state(scale)
    try:
        return L.set_fields(st, CA.suggest_view(st))
    except (ValueError, TypeError):
        return st


def legal_value(spec, v) -> bool:
    """True when the state value `v` (SI) is inside the bounds of the ControlSpec (an OPEN bound excludes its end, as lab_core's validation does)."""
    if spec.lo is not None and (v < spec.lo or (spec.lo_open and v <= spec.lo)):
        return False
    if spec.hi is not None and (v > spec.hi or (spec.hi_open and v >= spec.hi)):
        return False
    return True


def repair_rail(ctrl, row) -> tuple:
    """Move every rail END of a slider / log slider that the laboratory would REFUSE (the controller's own conversion `row.to_state`, the bounds of the field, and the cross-field rules of
    `lab_core.option_status` in the current configuration) inward to the nearest value it accepts: from the exact spec bound by relative steps of 1e-15, 1e-14, ... 1e-8 (the 15-digit
    rounding of `clean_float` can push the bound itself over it), then, for a conditional bound (range >= oscillation amplitude, f_m > 0, the chirp inside the kept window), by slider steps
    from the rail end. Returns the ends that were moved, e.g. ('max',). A rail that is already legal, a control that is not a slider, or an end that cannot be repaired (the learner then
    meets the named refusal, as before) is left alone; the value of the slider is never moved. Display arithmetic only."""
    if row.kind_widget not in ("slider", "logslider") or row.spec.kind != "float":
        return ()
    w, spec = row.widget, row.spec
    log = row.kind_widget == "logslider"
    disp = (lambda x: 10.0 ** x) if log else (lambda x: x)
    undisp = (lambda d: math.log10(d)) if log else (lambda d: d)

    def ok(d) -> bool:
        try:
            if log and not d > 0.0:
                return False
            v = row.to_state(d)
            # the bounds of the field AND the cross-field rules the laboratory applies to a typed value in the CURRENT configuration (R(t) >= 0 needs range >= oscillation amplitude;
            # an oscillation needs f_m > 0): the same `lab_core.option_status` the controller uses before it sets a value
            return legal_value(spec, v) and L.option_status(ctrl.state, spec.path, v)[0] != "REFUSED"
        except (ValueError, TypeError, ArithmeticError, L.LabRefusal):
            return False
    moved = []
    for end, bound, sign in (("min", spec.lo, +1.0), ("max", spec.hi, -1.0)):
        if bound is None or ok(disp(getattr(w, end))):
            continue
        b = float(bound) / spec.scale
        cands = [U.clean_float(b + sign * abs(b) * 10.0 ** k) for k in range(-15, -7)]
        if not log:                                                                   # a conditional bound (see `ok`): scan inward from the rail end, one slider step at a time
            cur = float(getattr(w, end))
            cands += [U.clean_float(cur + sign * abs(float(w.step)) * k) for k in range(1, 201)]
        val = disp(w.value)
        for c in cands:
            inward_of_value = (c <= val) if end == "min" else (c >= val)
            if ok(c) and inward_of_value and (c > 0.0 or not log):
                with ctrl.quiet():
                    setattr(w, end, undisp(c))
                moved.append(end)
                break
    return tuple(moved)


def display_refusal(row, msg: str) -> str:
    """The text of a refused typed value in the UNIT OF THE FIELD (review ui-A2a-R08). Only a bound violation of a field whose display unit differs from SI is rewritten, e.g.
    'generator.idle_s: must be >= 0 ms, got -5 ms'; every other message (choices, engine validation, parse errors) is returned unchanged."""
    spec = row.spec
    if spec.kind != "float" or spec.scale == 1.0:
        return msg
    try:
        v = float(row.state_value())
    except (ValueError, TypeError, ArithmeticError, L.LabRefusal):
        return msg
    if not math.isfinite(v):
        return msg
    unit = (" " + spec.display_unit) if spec.display_unit else ""
    got = f"{U.clean_float(v / spec.scale):.6g}{unit}"
    if spec.lo is not None and (v < spec.lo or (spec.lo_open and v <= spec.lo)):
        return f"{spec.path}: must be {'>' if spec.lo_open else '>='} {U.clean_float(spec.lo / spec.scale):.6g}{unit}, got {got}"
    if spec.hi is not None and (v > spec.hi or (spec.hi_open and v >= spec.hi)):
        return f"{spec.path}: must be {'<' if spec.hi_open else '<='} {U.clean_float(spec.hi / spec.scale):.6g}{unit}, got {got}"
    return msg


class WidgetPacer:
    """Context manager that sends the widget traffic of whatever runs inside it at a bounded pace: `ipywidgets.Widget.open` (the comm_open of a new widget) and `Widget._send` (every state
    message) are wrapped so that the kernel sleeps `pause_s` after every `batch` messages. The rate is then at most batch / pause_s messages per second whatever the machine (DERIVED:
    8 / 0.02 s = 400 per second against the 1000 of a default Jupyter server). The class attributes are restored on exit. Nothing is computed here."""

    def __init__(self, batch: int = PACE_BATCH, pause_s: float = PACE_PAUSE_S):
        if not isinstance(batch, int) or batch < 1 or not pause_s >= 0.0:
            raise LabRefusal("pace", f"batch must be an integer >= 1 and pause_s >= 0, got ({batch!r}, {pause_s!r})")
        self.batch, self.pause_s = batch, float(pause_s)
        self.count = self.pauses = 0
        self._saved = {}

    def __enter__(self):
        if W is None:
            return self
        for name in ("open", "_send"):
            original = getattr(W.Widget, name, None)
            if original is None:
                continue
            pacer = self

            def paced(widget, *args, _original=original, **kwargs):
                result = _original(widget, *args, **kwargs)
                pacer.count += 1
                if pacer.count >= pacer.batch:
                    pacer.count = 0
                    pacer.pauses += 1
                    time.sleep(pacer.pause_s)
                return result
            paced._fmcw_paced = True
            self._saved[name] = original
            setattr(W.Widget, name, paced)
        return self

    def __exit__(self, *exc):
        for name, original in self._saved.items():
            setattr(W.Widget, name, original)
        self._saved.clear()
        return False


def widget_pacing_active() -> bool:
    """True when `ipywidgets.Widget.open` / `_send` are already wrapped by a pacer (this module's, or the launch cell of NB-LAB, whose wrapper is a function named `paced`)."""
    if W is None:
        return False
    return any(getattr(getattr(W.Widget, n, None), "_fmcw_paced", False) or getattr(getattr(W.Widget, n, None), "__name__", "") == "paced" for n in ("open", "_send"))


def resolve_pace(pace):
    """(batch, pause_s) or None. `pace`: None = automatic (paced inside a real IPython kernel that is not Google Colab, unless FMCW_LAB_NO_PACE=1 or a pacer is already active); False = never;
    True = the default pace; (batch, pause_s) = that pace. Raises LabRefusal('pace') for anything else."""
    if pace is False:
        return None
    if pace is True:
        return (PACE_BATCH, PACE_PAUSE_S)
    if isinstance(pace, (tuple, list)) and len(pace) == 2:
        return (int(pace[0]), float(pace[1]))
    if pace is not None:
        raise LabRefusal("pace", f"must be None, a bool or (batch, pause_s), got {pace!r}")
    if W is None or os.environ.get("FMCW_LAB_NO_PACE") == "1" or "google.colab" in sys.modules or widget_pacing_active():
        return None
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except Exception:                                                # no IPython: not a notebook
        return None
    return (PACE_BATCH, PACE_PAUSE_S) if ip is not None and getattr(ip, "kernel", None) is not None else None


class _AppProbe:
    """Registered with `LabController.attach_view` for every block: the controller calls `set_overlay` at every status update of the block, which is the hook that keeps the status strip
    in step (no figure of its own)."""

    def __init__(self, app, block):
        self.app, self.block = app, block
        self.overlay = None
        self.renders = 0

    def set_overlay(self, text, render: bool = True):
        self.overlay = text
        self.app._status_event(self.block)


class LabApp:
    """The nine-scope laboratory. `LabApp(preset=None, scale='scaled_educational', mode='integrated', ...)`; `.widget` is the root to display (`.show()` does it with the guard), `.start()`
    computes the 'auto' blocks, `.panels` {block: scope panel}, `.ctrl`, `.store`, `.runner`, `.registry`, `.osc` / `.osc_panel`, `.session` / `.session_panel`, `.targets` (the one target
    editor), `.tabs`. `pace` (None: automatic, False, True or (batch, pause_s)) bounds the widget traffic of the build and of `start()` so that a default Jupyter server does not drop it
    (`WidgetPacer`, `resolve_pace`, PACE_NOTE). See the module docstring."""

    def __init__(self, *, preset=None, scale: str = "scaled_educational", state=None, mode=None, debounce_s: float = 0.3, backend: str = "auto", size_px=(880, 0), lazy: bool = True,
                 blocks=L.BLOCKS, registry=None, runner=None, export_dir="lab_exports", clock=None, cost_class_fn=None, cost_estimate_fn=None, store=None, pace=None):
        given = dict(locals())                                         # the arguments, taken in the function's own scope (also on Python < 3.12)
        kw = {k: v for k, v in given.items() if k not in ("self", "pace", "__class__")}
        self.pace = resolve_pace(pace)
        self.pacer = None
        # R02: ONE pacer for the actions after the build (state commits, deferred recomputations / redraws, Run); see `_action_paced`
        self.action_pacer = WidgetPacer(*self.pace) if self.pace is not None else None
        self._action_lock = UI_LOCK.__class__()                        # a re-entrant lock of its own, of the same type as UI_LOCK (this module's import whitelist has no threading module; it is held only for the bookkeeping)
        self._action_depth = 0
        self._action_entered = False
        with self._paced():
            self._construct(**kw)

    @contextlib.contextmanager
    def _action_paced(self):
        """Review ui-A2b-R02 (R02 diagnosis, build_lab/R02): the widget traffic of one USER ACTION is bounded exactly like the build's. 'Add target' sends 2 900 (two targets) to 5 100 (eight
        targets) widget messages in about one second from ONE kernel thread (MEASURED, `build_lab/R02/scripts/count_burst.py` and the kernel journal): the Jupyter server cannot drain its
        ZeroMQ subscription that fast, ZeroMQ drops single messages of the burst without a trace (the kernel sent them, the page never received them: 17 of 30 fresh sessions, 87 to 303
        comm_open per session) and the frontend then reports 'widget model not found' for a container that refers to a model it never got. While this context is open the class attributes
        `Widget.open` / `Widget._send` pause 0.02 s every 8 messages (`WidgetPacer`: at most 400 messages per second, the same bound as the build), and are restored when the LAST nested /
        concurrent user leaves (a re-entrant, thread-safe reference count: a commit that triggers a recomputation, the debounce timer and a widget callback never double-patch the class).
        Not used without a pace (no kernel, Colab, FMCW_LAB_NO_PACE=1) and never doubled with a pacer that is already active (the launch cell of NB-LAB, the build's own pacer)."""
        pacer = self.action_pacer
        if pacer is None:
            yield
            return
        with self._action_lock:
            if self._action_depth == 0 and not widget_pacing_active():
                pacer.__enter__()
                self._action_entered = True
            self._action_depth += 1
        try:
            yield
        finally:
            with self._action_lock:
                self._action_depth -= 1
                if self._action_depth == 0 and self._action_entered:
                    pacer.__exit__(None, None, None)
                    self._action_entered = False

    def _paced(self):
        """The pacing context of this app: a `WidgetPacer` of `self.pace` when pacing is wanted and none is active (a launch cell that paces already is never doubled), else a no-op."""
        import contextlib
        if self.pace is None or widget_pacing_active():
            return contextlib.nullcontext()
        self.pacer = WidgetPacer(*self.pace)
        return self.pacer

    def _construct(self, *, preset=None, scale: str = "scaled_educational", state=None, mode=None, debounce_s: float = 0.3, backend: str = "auto", size_px=(880, 0), lazy: bool = True,
                   blocks=L.BLOCKS, registry=None, runner=None, export_dir="lab_exports", clock=None, cost_class_fn=None, cost_estimate_fn=None, store=None):
        U._need_widgets()
        blocks = tuple(blocks)
        bad = [b for b in blocks if b not in L.BLOCKS]
        if bad or not blocks:
            raise LabRefusal("blocks", f"must be a non-empty subset of {L.BLOCKS}, got {blocks!r}")
        if state is not None and preset is not None:
            raise LabRefusal("state", "give a preset or a state, not both")
        st = state if state is not None else (L.preset_state(preset) if preset else fitted_default_state(scale))          # the DEFAULT scene (no state, no preset) opens on the fitted view window
        if mode is not None:
            st = st.with_mode(mode)
        st = S.canonical_inactive(st)                               # an inactive leftover is never part of the displayed state (see `_serialise_controller`)
        self.blocks = tuple(b for b in L.BLOCKS if b in blocks)
        self.store = store if store is not None else L.LabStore(st)
        self.registry = registry if registry is not None else U.TraceRegistry()
        self.ctrl = U.LabController(self.store, cost_class_fn=cost_class_fn, cost_estimate_fn=cost_estimate_fn, debounce_s=debounce_s, backend=backend, registry=self.registry)
        self.runner = runner if runner is not None else AppChainRunner()
        harden_runner(self.runner)                                      # a plain ChainRunner handed in is made order-independent in isolated mode (see `harden_runner`)
        VA.shared_runner(self.ctrl, self.runner)
        self._serialise_controller()
        self._guard_controls()
        self.size_px = size_px
        self.env = U.check_environment()
        self.errors = []
        self.last_change = None
        self.last_run = None
        self._reset_paths = ()
        self._loading_ref = False
        self._preset_shown = None
        self._preset_hashes = {}
        self._status_quiet = 0
        self._ready = False
        self._repairing = False
        self._seen_status = {}
        self.status_refreshes_skipped = 0                                # B2a (P4): status events that repeated the status already shown (see `_status_event`)
        self.panels = {}
        a = tuple(b for b in BLOCKS_A if b in self.blocks)
        b = tuple(x for x in BLOCKS_B if x in self.blocks)
        if a:
            self.panels.update(VA.make_panels(self.ctrl, self.runner, blocks=a, lazy=lazy, include_mode=False, size_px=size_px))
        if b:
            self.panels.update(VB.make_panels(self.ctrl, self.runner, blocks=b, lazy=lazy, include_mode=False, size_px=size_px))
        for x in BLOCKS_C:
            if x in self.blocks:
                self.panels[x] = VC.make_panel(x, self.ctrl, runner=self.runner, size_px=size_px)
        self.panels = {k: self.panels[k] for k in self.blocks}
        self._guard_scene()
        self._harmonise_mode_texts()
        self._clarify_inactive_if_chain()
        self._group_theory()
        self.targets = getattr(self.panels.get("B4"), "targets", None)
        self._lock_editor()
        # ---- status probes (one per block) and the oscilloscope / session
        self._probes = {}
        for blk in self.blocks:
            self._probes[blk] = _AppProbe(self, blk)
            self.ctrl.attach_view(blk, self._probes[blk])
        self.watch = O.RegistryWatch(self.registry, lambda: self.store.state, self.ctrl.block_status, preview_fn=self._is_theory_preview)
        self.osc = O.Oscilloscope(self.registry, lambda: self.store.state, self.ctrl.block_status, puller=self._pull, watch=self.watch)
        self.osc_panel = O.OscilloscopePanel(self.osc, self.ctrl, size_px=size_px, loader=self._load_all_plots, blocks=self.blocks)
        self.session = S.Session(self.ctrl, self.watch, osc=self.osc, clock=clock, directory=export_dir, puller=self._pull, loader=self._load_all_plots, plots=self._plot_ids)
        self.session_panel = S.SessionPanel(self.session, size_px=size_px)
        # ---- global header and status strip
        self._build_header()
        self.store.subscribe(self._on_store)
        scopes = [(APP_TAB_TITLES[x], self.panels[x].widget, TAB_BLOCKS[x]) for x in self.blocks]
        self._osc_index = len(scopes)
        scopes.append((APP_TAB_TITLES["osc"], self.osc_panel.widget, ()))
        self._session_index = len(scopes)
        scopes.append((APP_TAB_TITLES["session"], self.session_panel.widget, ()))
        self.tabs = self.ctrl.scope_tabs(scopes, panels=self.panels)
        U.tag(self.tabs, "app:tabs")
        self.tabs.observe(self._tab_changed, names="selected_index")
        self._tab_changed(None)
        self.widget = U.tag(W.VBox([self.header, self.global_box, self.strip_box, self.ctrl.message, self.tabs, self.footer]), "app:root")
        self._register_tags()
        self._ready = True
        self._sync_preset_dropdown()
        self.sync_shared_controls()
        self.refresh_status()

    # ------------------------------------------------------------------ construction
    def _serialise_controller(self):
        """Every state change and every computation of this laboratory runs under ONE lock (`lab_view_a.UI_LOCK`, the lock of every display update). MEASURED in the real frontend: the
        callbacks of a widget edited in the browser run on a kernel subshell thread while the debounced recomputation runs on a timer / loop thread, and `lab_chain._no_truth` (the
        runtime guard of the estimator rule) replaces `motion_scene.ground_truth` MODULE-WIDE while scope 9 computes: an edit that reached another block meanwhile saw its scope
        REFUSED with 'ground truth requested while an estimator is running' (a race, not a scientific refusal). The controller and the store belong to lab_ui / lab_core, so the
        serialisation is applied to THIS instance (instance attributes shadowing the methods): `store._commit` (set / set_many / replace / reset), `ctrl._compute`, `ctrl._flush_auto`,
        `ctrl.run`, `ctrl.start`. The lock is re-entrant, so a computation that changes the state does not deadlock; the debouncer's own lock is never held while waiting for it."""
        def locked(fn):
            @functools.wraps(fn)
            def wrapper(*a, **k):
                with UI_LOCK, self._action_paced():                    # R02: the widget traffic of the action is bounded (see `_action_paced`)
                    return fn(*a, **k)
            return wrapper
        for name in ("_compute", "_flush_auto", "run", "start"):
            setattr(self.ctrl, name, locked(getattr(self.ctrl, name)))
        run_deferred = self.ctrl.debouncer._run

        @functools.wraps(run_deferred)
        def run_deferred_paced(fn):
            """The deferred calls (recomputations, figure redraws, table refreshes) send their widget traffic at the same bounded pace as the commit that scheduled them."""
            with self._action_paced():
                return run_deferred(fn)
        self.ctrl.debouncer._run = run_deferred_paced
        commit = self.store._commit

        @functools.wraps(commit)
        def commit_canonical(new, paths):
            """Every state of this laboratory is committed without INACTIVE leftovers (`lab_session.canonical_inactive`): a value typed into a field that later became inactive (a period of a
            periodic initial state that went back to 'rest') is not hashed but IS passed to the engine by the chain runner, which refuses it, so the same hash would be CURRENT in the session
            that computed it earlier and REFUSED in a fresh one (and after Save / Load). The hashes do not move; the strip names the fields that returned to their defaults."""
            with UI_LOCK, self._action_paced():                         # R02: the rebuild of the target rows / controls of every scope is a burst of thousands of widget messages
                canon = S.canonical_inactive(new)
                self._reset_paths = S.inactive_leftovers(new) if canon is not new else ()
                return commit(canon, paths)
        self.store._commit = commit_canonical
        # R02c (R02bV-01): the READ of the state a change is computed from and its COMMIT are ONE critical section. In JupyterLab 4.6 (comms over a kernel subshell) and
        # ipykernel 7.4 the 'Add target' click (a button created by the launch cell) runs on the MAIN thread while an edit of a row control (created inside an Add click) runs
        # on the comm-target SUBSHELL thread (MEASURED, build_lab/R02c). `LabStore.set / set_many / reset` compute the new state from `store.state` BEFORE `_commit` takes the
        # lock, and the editor builds its TargetChange from a state read before its commit: an edit computed on the state before an add and committed after it silently
        # REMOVED the added target (the next Add then re-created the same id: R02bV-01), and an add computed before an edit and committed after it reverted the edit.
        # Re-entrant lock: a commit inside these calls does not deadlock.
        for name in ("set", "set_many", "reset"):
            setattr(self.store, name, locked(getattr(self.store, name)))
        orig_reset, orig_load = self.ctrl.reset, self.ctrl._load_preset

        def reset(preset=None):
            if preset is None:                                          # the default scene is the FITTED one (`fitted_default_state`), the same the application opened with
                ch = self.store.replace(U.dataclasses_replace_mode(fitted_default_state(self.store.state.scale), self.store.state.mode))
            else:
                ch = orig_reset(preset)
            st = self.store.state
            self.ctrl.notify("configuration reset to " + (f"preset {preset}" if preset else f"the default scene of scale {st.scale} ({st.record.n_samples} samples at "
                                                                                        f"{U.eng_format(st.record.fs_hz, 'Hz')})") + f"; mode {st.mode} kept", "info")
            return ch

        def load_preset(name):
            if not name:
                self.ctrl.notify("choose a preset in the list first: '(current configuration)' is the configuration on screen", "refused")
                return None
            return orig_load(name)
        self.ctrl.reset, self.ctrl._load_preset = locked(reset), locked(load_preset)        # R02c: they read the mode / scale they keep from the state they replace

        def change_scale(row, new):                                     # lab_ui's chooser loads `default_state(new)`: the unfitted window; the fitted default scene of that scale instead
            self.store.replace(U.dataclasses_replace_mode(fitted_default_state(new), self.store.state.mode))
            self.ctrl.notify(f"scale changed to {new}: the default scene of that scale was loaded", "info")
        self.ctrl._change_scale = locked(change_scale)
        self._atomic = locked                                           # R02c: used by `_construct` for the target editor's operations (`_lock_editor`)

    def _lock_editor(self):
        """R02c (R02bV-01): the target editor's operations (add / remove / reference scene / load scene: `lab_view_b.TargetEditor._operate`, or the plain `lab_ui.TargetTable`
        operations) read the state, build the new target list from it and commit it: that read and that commit run under the ONE lock of every commit (`_serialise_controller`),
        so an edit committed meanwhile from another kernel thread is never undone by the operation, and the operation is never undone by an edit computed before it.
        Instance attributes shadow the methods (the buttons' callbacks look them up at call time); nothing else changes."""
        t = self.targets
        names = () if t is None else (("_operate",) if hasattr(t, "_operate") else ("add", "remove", "reference"))
        for name in names:
            setattr(t, name, self._atomic(getattr(t, name)))
        # R02c fix pass 1 (R02cV-01): the scope-8 'Apply example' handler (`lab_view_c.ScopePanel.apply_example`) computes the new state from `store.state` and then
        # `store.replace`s it; its buttons were made by the launch cell, so the click runs on the MAIN thread while a target-row edit runs on the comm SUBSHELL thread (measured,
        # build_lab/R02c/verify/v_kernel_window_adc.py): the same read-modify-write window, an edit committed in between was silently reverted. The buttons' lambdas look the
        # method up at call time, so an instance attribute makes the read and the replace ONE critical section under UI_LOCK (the panel's code is unchanged).
        for panel in self.panels.values():
            fn = getattr(panel, "apply_example", None)
            if callable(fn):
                panel.apply_example = self._atomic(fn)

    def _is_theory_preview(self, entry) -> bool:
        """True when the registered trace belongs to a plot that its scope panel draws as a THEORY PREVIEW (VAL ped-VAL-01: the analytic filter responses of scope 7 while the IF chain has no
        result). The panel knows (`PlotData.theory_preview`); the registry does not. Read-only; a panel without slots (scopes 1-6) never has one."""
        panel = self.panels.get(entry.block)
        slots = getattr(panel, "slots", None)
        if not slots:
            return False
        slot = slots.get((entry.plot_id or entry.source or "").split("#")[0])
        plot = getattr(slot, "plot", None)
        return bool(plot is not None and getattr(plot, "theory_preview", False))

    def _harmonise_mode_texts(self):
        """ONE rule for the isolated mode in every sentence the laboratory shows (review ped-A2a-P02): a change in a block moves ONLY that block (`lab_core.invalidated_blocks` and `MODE_NOTES`),
        but the mode chip of scopes 7-9 (lab_view_c) says 'only this block and what follows change'. The chip belongs to lab_view_c (the owner corrects the sentence, OPEN in
        DECISIONS_PENDING); until then the panels' own chip widget is rewritten whenever the panel sets it (a no-op once the sentence is gone from the source)."""
        bad, good = ISOLATED_CHIP_OLD, ISOLATED_CHIP_NEW

        def fix(change, w):
            v = change["new"]
            if isinstance(v, str) and bad in v:
                w.value = v.replace(bad, good)
        for blk in BLOCKS_C:
            w = getattr(self.panels.get(blk), "mode_html", None)
            if w is None:
                continue
            w.observe(lambda ch, w=w: fix(ch, w), names="value")
            fix({"new": w.value}, w)

    def _group_theory(self):
        """Scopes 1-3 (lab_view_a) list their eight to thirteen collapsed content sections (equations, derivations, units, ...) as separate accordion headers BEFORE the controls and the first figure;
        scopes 4-9 already hold them in ONE collapsed "Theory of this scope" accordion (lab_view_b / lab_view_c). The shell gives scopes 1-3 the same shape (review ped-A2a-P10, the part that is
        reachable from the shell): the section accordion is moved, unchanged, inside one collapsed outer accordion with the title of lab_view_b, so the page lists 1 theory header instead of 8 - 13.
        The controls, their number and their order are NOT changed (the other half of P10, about 8 primary controls with an 'Advanced' group and the plot beside the controls, belongs to lab_view_a).
        Idempotent; a panel whose header has another shape is left alone."""
        for blk, panel in self.panels.items():
            head = getattr(panel, "header", None)
            kids = tuple(getattr(head, "children", ()) or ())
            if len(kids) != 2 or not isinstance(kids[1], W.Accordion) or len(kids[1].children) < 2 or getattr(panel, "theory", None) is not None:
                continue
            theory = W.Accordion(children=[kids[1]])
            theory.set_title(0, THEORY_TITLE)
            theory.selected_index = None
            U.tag(theory, f"view:{blk}:theory")
            head.children = (kids[0], theory)
            panel.theory = theory

    def _guard_controls(self):
        """Two shell guards on the controller of THIS laboratory (instance attributes shadowing `LabController.make_control` / `_reject`, like `_serialise_controller`; the lasting
        fixes belong to lab_ui, OPEN in DECISIONS_PENDING). Round-2 review ui-A2a-R04 and ui-A2a-R08.

        R04 - a slider whose rail END is a value the laboratory then REFUSES (the +/-2 pi rails of the phase controls are the 15-digit rounding `clean_float` of 2 pi, 6.28318530717959,
        which is above the legal 6.283185307179586; the rails of the open-bound controls start at the open bound itself, 0): after a control is made, each rail end that the controller's own
        conversion `to_state` maps outside the legal domain is moved INWARD to the nearest value that survives the conversion (`repair_rail`); nothing is clamped silently at run time and a
        legal rail is never touched.
        R08 - a refused typed value was reported in SI units while the field shows another unit ('must be >= 0.0, got -0.005' for a field in ms): the message of a bound violation is
        rewritten in the unit of the field (`display_refusal`); any other refusal keeps the text of the engine."""
        ctrl = self.ctrl
        orig_make, orig_reject = ctrl.make_control, ctrl._reject

        @functools.wraps(orig_make)
        def make_control(path_or_spec, **kw):
            row = orig_make(path_or_spec, **kw)
            repair_rail(ctrl, row)
            return row

        @functools.wraps(orig_reject)
        def reject(row, msg, revert=False):
            return orig_reject(row, display_refusal(row, msg), revert)
        ctrl.make_control = make_control
        ctrl._reject = reject

    def _clarify_inactive_if_chain(self):
        """Round-2 review ui-A2a-R10: scope 7 with the IF chain DISABLED (the default) is CURRENT - the block is a pass-through - yet its message said that 'no figure is shown for this block
        until it is computed for the current configuration', as if the block were pending. The message of the scope-7 panel (an instance attribute shadowing `block_message`, like
        `_harmonise_mode_texts`) now says what is true: the IF chain is disabled and there is nothing to draw until it is enabled. The text belongs to lab_view_c (OPEN in DECISIONS_PENDING)."""
        panel = self.panels.get("B7")
        if panel is None or not hasattr(panel, "block_message"):
            return
        orig = panel.block_message
        tail = " no figure is shown for this block until it is computed for the current configuration"

        @functools.wraps(orig)
        def block_message():
            msg = orig()
            try:
                disabled = not panel.effective_state().if_chain.enabled
            except Exception:                                      # a panel without that API keeps its own message
                return msg
            if disabled and msg.endswith(tail) and panel.status() == "CURRENT":
                return msg[:-len(tail)] + " the IF chain is DISABLED, so scope 7 applies no filter (the mixer output goes on to the ADC as it is) and has no figure; enable the IF chain in this scope to see the filter"
            return msg
        panel.block_message = block_message

    def _guard_scene(self):
        """A scene with no enabled target is REFUSED by NAME for scope 3 as it already is for scope 4 (`targets: the scene has no enabled target`): `lab_core.validate` states it for B4 only, and
        the engine run of B3 then died with numpy's 'zero-size array to reduction operation minimum which has no identity', which scope 3 showed as its refusal (review ui-A2a-R03). The compute
        registered for B3 is wrapped with the scene check (a validity rule, no physics); the controller records the named refusal like any other. The lasting fix is in lab_core.validate /
        lab_view_a (OPEN, DECISIONS_PENDING)."""
        for blk in ("B3",):
            fn = self.ctrl._computes.get(blk)
            if fn is None:
                continue

            def guarded(state, _fn=fn):
                if not state.targets.enabled:
                    raise LabRefusal("targets", "the scene has no enabled target (the echo of scope 3 needs at least one)")
                return _fn(state)
            self.ctrl._computes[blk] = guarded

    def _tag_button(self, tag_, desc, **kw):
        return U.tag(W.Button(description=desc, layout=U._layout(width=kw.pop("width", "150px")), **kw), tag_)

    def _build_header(self):
        c = self.ctrl
        self.header = U.tag(W.HTMLMath(value="<h2>FMCW EduSim: interactive radar laboratory</h2><p>Nine scopes follow the signal from the generator to the digital "
                                             "processing: <b>1 generation / VCO, 2 transmission, 3 propagation, 4 targets, 5 reception, 6 mixer + I/Q, 7 IF filters, 8 ADC, "
                                             "9 digital processing</b>. In <b>integrated</b> mode (the default) change a parameter in one scope and watch every later scope follow; "
                                             "<b>isolated</b> mode freezes everything upstream of the block you study at canonical values, so only that block moves. The Oscilloscope "
                                             "tab overlays signals of any blocks and the Experiments tab saves, compares and exports. "
                                             f"{U.chip_html('INFO', 'SYNTHETIC: every number is a simulation; laboratory values are EXAMPLES or UNKNOWN; clutter is DEFERRED')}</p>"), "app:header")
        self.mode_row = c.make_control("mode")
        self.scale_row = c.make_control("scale")
        self.mode_note = U._html("", "app:mode-note")
        self.preset_box = c.preset_selector()
        dd = c.widget_by_tag("preset-dropdown")
        if dd is not None:                                           # the chooser starts on the configuration on screen, never on the first preset of the list
            dd.options = [(CURRENT_CONFIGURATION, "")] + [(n, n) for n in L.preset_names()]
            dd.value = ""
        self.reset_button = c.reset_button()
        self.run_all_button = self._tag_button("app:run-all", "Run all", button_style="primary", tooltip="compute every stale block in chain order (the 'run' blocks included)")
        self.run_all_button.on_click(lambda _b: self.run_all())
        self.ref_buttons = {}
        for kind in REFERENCE_PRESETS:
            b = self._tag_button(f"app:ref-{kind}", f"0.2 Hz {kind.upper() if kind in ('cw', 'sfcw') else kind}", button_style="info", width="150px",
                                 tooltip=f"load the 0.2 Hz reference experiment with a {kind} waveform ({REFERENCE_PRESETS[kind]}) and run it. " + REFERENCE_NOTE)
            b.on_click(lambda _b, k=kind: self.load_reference(k))
            self.ref_buttons[kind] = b
        self.ref_run = U.tag(W.Checkbox(value=True, description="run after loading", indent=False, layout=U._layout(width="170px")), "app:ref-run")
        self.ref_message = U._html("", "app:ref-message")
        row = lambda *ch: W.HBox(list(ch), layout=U._layout(flex_flow="row wrap", align_items="center"))
        self.global_box = U.tag(W.VBox([
            row(self.mode_row.box, self.scale_row.box), self.mode_note,
            row(self.preset_box, self.reset_button, self.run_all_button),
            row(W.HTML(value="<b>0.2 Hz reference experiment:</b>"), *self.ref_buttons.values(), self.ref_run), self.ref_message]), "app:global")
        self.summary_html = U._html("", "app:summary")
        self.change_html = U._html("", "app:change")
        self.chips = {b: U._html("", f"app:block:{b}") for b in self.blocks}
        self.cost_html = U._html("", "app:cost")
        cost_acc = W.Accordion(children=[self.cost_html])
        cost_acc.set_title(0, "Cost class of every block (declared; the estimate is EMPIRICAL, this machine)")
        cost_acc.selected_index = None
        U.tag(cost_acc, "app:cost-acc")
        self.strip_box = U.tag(W.VBox([self.summary_html, W.HBox(list(self.chips.values()), layout=U._layout(flex_flow="row wrap")), self.change_html, cost_acc]), "app:status")
        self.footer = U.tag(W.HTML(value='<div style="font-size:85%;color:#555;margin-top:6px">SYNTHETIC. Colab and the Colab-provided ipywidgets 7.7.1: PENDING (not tested here). '
                                         'Real-hardware conclusions are not supported by this laboratory. Estimators consume only the digitalized record; the simulated truth is drawn '
                                         'next to an estimate for comparison.</div>'), "app:footer")

    def _register_tags(self):
        for w in U.walk(self.widget):
            t = getattr(w, "_lab_tag", None)
            if t:
                self.ctrl._tags.setdefault(t, w)

    # ------------------------------------------------------------------ pulling / loading plots for the oscilloscope
    def _pull(self, block: str, plot_id: str) -> bool:
        """The oscilloscope's request: redraw `plot_id` of the scope of `block` (a hidden lazy scope does not redraw by itself). A / B panels select the plot's tab; scope 7-9 panels show it."""
        p = self.panels.get(block)
        if p is None:
            return False
        plots = getattr(p, "plots", None)
        if plots is not None and plot_id in plots:
            visible = p.visible_plot() if hasattr(p, "visible_plot") else None
            if visible == plot_id:
                p.render_all()                                   # the open tab is stale only while its debounced redraw is pending: draw it (and the others) now
            else:
                p.select_plot(plot_id)                           # the tab is opened in the hidden scope: it redraws that plot for the current configuration
            return True
        slots = getattr(p, "slots", None)
        if slots is not None and plot_id in slots:
            p.refresh()                                          # scopes 7-9 withdraw their traces while the block is refused and do not republish them by themselves when it recovers
            try:
                p.show(plot_id)
            except LabRefusal:
                return False                                     # the plot has no tab for this configuration (it cannot be produced): there is nothing to pull
            return True
        return False

    def _plot_ids(self) -> dict:
        """{block: plot ids} of every scope panel (the plots a snapshot expects a trace from)."""
        out = {}
        for b, p in self.panels.items():
            ids = getattr(p, "plots", None)
            if ids is None:
                ids = getattr(p, "slots", None)
            out[b] = tuple(ids) if ids is not None else ()
        return out

    def _load_all_plots(self, blocks=None) -> int:
        """Draw every plot of the scopes of `blocks` once (A / B panels: `render_all`; 7-9: `refresh`), so that all their traces are registered. Returns the number of plots drawn."""
        n = 0
        for b in (blocks or self.blocks):
            p = self.panels.get(b)
            if p is None:
                continue
            if hasattr(p, "render_all"):
                p.render_all()
                n += len(p.plots)
            elif hasattr(p, "refresh"):
                p.refresh()
                n += len(getattr(p, "slots", ()))
        return n

    # ------------------------------------------------------------------ shared controls
    def sync_shared_controls(self) -> int:
        """Keep every widget of a field in step with the state. A field two scopes show (the target rows of scopes 2, 3, 4; `tx.a_in_v`; `mixer.noise_seed`) is one control row in the
        controller's registry; another panel's widget for the same path was replaced there and is no longer refreshed by the controller (it still WRITES to the state). Those widgets are
        refreshed here. Returns the number of widgets refreshed."""
        n = 0
        with UI_LOCK:
            for blk, p in self.panels.items():
                rows = getattr(p, "rows", None) or getattr(p, "control_rows", None) or {}
                for path, row in list(rows.items()):
                    if type(row).__name__ == "MirrorRow" or self.ctrl.rows.get(path) is row:
                        continue
                    try:
                        self.ctrl._refresh_control(row)
                        n += 1
                    except Exception as exc:                       # never abort the state-change callback; recorded
                        self.errors.append((blk, path, f"{type(exc).__name__}: {exc}"))
        return n

    # ------------------------------------------------------------------ store / status
    def _preset_hash(self, name: str, mode: str) -> str:
        key = (name, mode)
        if key not in self._preset_hashes:
            self._preset_hashes[key] = S.config_hash(L.preset_state(name).with_mode(mode))
        return self._preset_hashes[key]

    def displayed_preset(self) -> str:
        """The preset the displayed configuration IS ('' when it is not one): the state carries the preset's name, and its whole-configuration hash (mode included) equals the preset's, so a
        preset that was edited since it was loaded, a reset and the default scene are '(current configuration)'."""
        st = self.store.state
        if st.name in L.preset_names() and S.config_hash(st) == self._preset_hash(st.name, st.mode):
            return st.name
        return ""

    def _sync_preset_dropdown(self):
        """The preset chooser shows the preset that the displayed configuration IS, else '(current configuration)'. It follows the configuration only when that changes, so a preset the learner
        picked and has not loaded yet stays picked while they edit something else."""
        dd = self.ctrl.widget_by_tag("preset-dropdown")
        want = self.displayed_preset()
        if dd is None or want == self._preset_shown:
            return
        before, self._preset_shown = self._preset_shown, want
        if want:                                                    # a preset was loaded: the chooser shows it at once
            if dd.value != want:
                dd.value = want
            return
        # the configuration is no preset any more (an edit, a reset): the chooser returns to '(current configuration)' AFTER the quiet window and only if the learner has not picked another
        # preset meanwhile. Rewriting a widget at once would race with a pick made in the browser while this handler is still busy (the frontend's own update would overwrite the pick).
        self.ctrl.debouncer.call(("app", "preset-chooser"), lambda: self._chooser_to_current(before))

    def _chooser_to_current(self, before):
        dd = self.ctrl.widget_by_tag("preset-dropdown")
        with UI_LOCK:
            if dd is not None and self._preset_shown == "" and dd.value == (before or ""):
                dd.value = ""

    def _on_store(self, ch):
        coupled = tuple(b for b in CA.GUARDED_BLOCKS if b not in ch.changed and CA.coupling_key(b, ch.old) != CA.coupling_key(b, ch.new))
        self.last_change = {"paths": tuple(ch.paths), "changed": tuple(ch.changed), "mode": ch.new.mode, "scale": ch.new.scale, "coupled": coupled,
                            "inactive_reset": tuple(self._reset_paths), "name": ch.new.name, "n_samples": ch.new.record.n_samples, "fs_hz": ch.new.record.fs_hz,
                            "why_none": why_unchanged(ch.paths, ch.new) if not ch.changed and not coupled and tuple(ch.paths) != ("state",) else ""}
        if not self._ready:
            return
        if not self._loading_ref:
            self.ref_message.value = ""                                   # the reference note describes the configuration that was just loaded, not a later one
        self._sync_preset_dropdown()
        try:
            self.sync_shared_controls()
        except Exception as exc:                                    # recorded and shown, the committed change is never hidden
            self.errors.append(("sync", f"{type(exc).__name__}: {exc}"))
        self.refresh_status()

    def _status_event(self, block):
        if self._status_quiet or not self._ready:
            return
        new = self.ctrl.block_status(block)
        old = self._seen_status.get(block)
        self._seen_status[block] = new
        if block in BLOCKS_C and new == "CURRENT" and old in ("REFUSED", "NOT_EVALUATED", "ERROR", "NOT_COMPUTED") and not self._repairing:
            self._repair_traces(block)
        if new == old:
            # B2a (P4, measured: build_lab/B2a): the controller calls the probe at EVERY status update of a block, most of them repeating the status the strip already shows (about
            # 30 per integrated-chain edit, each recomputing the nine block hashes). The strip is a function of the state (refreshed by `_on_store` at every commit) and of the
            # block statuses, and every status CHANGE of a block reaches this hook for that block (lab_ui `_refresh_block` -> `_apply_views`): an unchanged status changes nothing
            # the strip shows, so it is not rebuilt. The final strip is identical; only repeated identical refreshes are skipped.
            self.status_refreshes_skipped += 1
            return
        self.refresh_status()

    def _repair_traces(self, block):
        """Scopes 7-9 withdraw their traces from the registry while their block is refused / not evaluated and do not republish them by themselves when it is current again (the plot
        slot sees an unchanged key): a block that just became CURRENT after such a status redraws its plots from the held results (no engine recomputation) so that its traces return
        to the oscilloscope and to the snapshots."""
        self._repairing = True
        try:
            p = self.panels.get(block)
            if p is not None and hasattr(p, "refresh"):
                p.refresh()
        except Exception as exc:                                    # recorded, never raised into the controller
            self.errors.append((block, "repair", f"{type(exc).__name__}: {exc}"))
        finally:
            self._repairing = False

    def _tab_changed(self, _ch):
        i = self.tabs.selected_index
        with UI_LOCK:
            self.osc_panel.set_visible(i == self._osc_index)
            self.session_panel.cmp_view.suspend(i != self._session_index)

    def select_scope(self, block: str):
        """Show the tab of `block` ('B1' ... 'B9'), 'osc' or 'session'."""
        titles = [APP_TAB_TITLES[b] for b in self.blocks] + [APP_TAB_TITLES["osc"], APP_TAB_TITLES["session"]]
        key = APP_TAB_TITLES.get(block)
        if key not in titles:
            raise LabRefusal("block", f"no tab {block!r} (known: {list(self.blocks) + ['osc', 'session']})")
        self.tabs.selected_index = titles.index(key)

    def config_hash(self) -> str:
        return S.config_hash(self.store.state)

    def status_summary(self) -> dict:
        """The status of the whole laboratory (what the strip shows): mode, scale, record, config hash, per-block status, the stale / refused / not-computed / running lists, the last
        change, the declared cost class and estimate of every block, and the reason of every REFUSED / NOT_EVALUATED / ERROR block."""
        c, st = self.ctrl, self.store.state
        stat = {b: c.block_status(b) for b in self.blocks}
        reasons = {b: c._status_text(b, s) for b, s in stat.items() if s in ("REFUSED", "NOT_EVALUATED", "ERROR")}
        return {"mode": st.mode, "scale": st.scale, "record": {"fs_hz": st.record.fs_hz, "n_samples": st.record.n_samples}, "config_hash": S.config_hash(st), "blocks": stat,
                "current": [b for b, s in stat.items() if s == "CURRENT"], "stale": [b for b, s in stat.items() if s == "STALE"],
                "not_computed": [b for b, s in stat.items() if s == "NOT_COMPUTED"], "running": [b for b, s in stat.items() if s == "RUNNING"],
                "refused": [b for b, s in stat.items() if s in ("REFUSED", "NOT_EVALUATED", "ERROR")], "reasons": reasons, "last_change": self.last_change,
                "cost": {b: c.block_cost(b) for b in self.blocks}}

    def cost_report(self) -> dict:
        """{block: (cost class, estimated seconds)}: the DECLARED cost class of every block for the displayed configuration (lab_core.cost_class; the seconds are EMPIRICAL)."""
        return {b: self.ctrl.block_cost(b) for b in self.blocks}

    def refresh_status(self):
        """Rebuild the status strip from the controller (idempotent: assigning an equal value sends nothing)."""
        with UI_LOCK:
            try:
                s = self.status_summary()
            except Exception as exc:                                # the strip must never abort a controller callback
                self.errors.append(("status", f"{type(exc).__name__}: {exc}"))
                return None
            mode = s["mode"]
            note = MODE_NOTES[mode]
            self.mode_note.value = f'<div style="font-size:90%;margin:2px 0">{U.chip_html("MODEL" if mode == "integrated" else "DERIVED_CONDITIONAL", mode.upper())} {U._esc(note)}</div>'
            rec = s["record"]
            lists = lambda xs: ", ".join(xs) if xs else "none"
            self.summary_html.value = (f'<div class="lab-strip" style="font-size:92%"><b>mode</b> <span data-role="mode">{U._esc(mode)}</span> &middot; <b>scene scale</b> '
                                       f'<span data-role="scale">{U._esc(s["scale"])}</span> &middot; <b>record</b> {rec["n_samples"]} samples at {U.eng_format(rec["fs_hz"], "Hz")} &middot; '
                                       f'<b>configuration</b> <code data-role="hash">{s["config_hash"][:12]}</code> &middot; <b>stale</b> <span data-role="stale">{lists(s["stale"])}</span> '
                                       f'&middot; <b>not computed</b> <span data-role="not-computed">{lists(s["not_computed"])}</span> &middot; <b>refused / blocked</b> '
                                       f'<span data-role="refused">{lists(s["refused"])}</span> &middot; <b>running</b> <span data-role="running">{lists(s["running"])}</span></div>')
            for b, w in self.chips.items():
                status = s["blocks"][b]
                why = s["reasons"].get(b, "")
                w.value = f'<span class="lab-block-chip" data-block="{b}" data-status="{status}"><b>{b}</b> {U.chip_html(status, why[:90] if why else "", title=why)}</span> '
            ch = s["last_change"]
            if ch is None:
                self.change_html.value = '<div style="font-size:88%">no change yet</div>'
            else:
                what = ((f"configuration replaced by '{ch['name']}' (scale {ch['scale']}, record {ch['n_samples']} samples at {U.eng_format(ch['fs_hz'], 'Hz')})")
                        if ch["paths"] == ("state",) else "changed: " + ", ".join(ch["paths"][:4]) + (" ..." if len(ch["paths"]) > 4 else ""))
                none = f"none ({ch['why_none']})" if ch.get("why_none") else "none"
                coupled = (f' ; also recomputed because their result reads the parameter although their hash does not: <b data-role="coupled">{U._esc(", ".join(ch["coupled"]))}</b>'
                           if ch.get("coupled") else "")
                reset = (f' ; inactive field(s) returned to their defaults: <span data-role="inactive-reset">{U._esc(", ".join(ch["inactive_reset"]))}</span>' if ch.get("inactive_reset") else "")
                self.change_html.value = (f'<div style="font-size:88%" class="lab-lastchange">last change &mdash; {U._esc(what)} &rarr; blocks made obsolete ({U._esc(ch["mode"])}): '
                                          f'<b data-role="obsolete">{U._esc(", ".join(ch["changed"]) or none)}</b>{coupled}{reset}</div>')
            rows = "".join(f'<tr data-block="{b}"><td><b>{b}</b></td><td>{U._esc(L.BLOCK_TITLES[b])}</td><td data-role="class">{cls}</td><td>{est:.2f} s</td></tr>' for b, (cls, est) in s["cost"].items())
            self.cost_html.value = (f'<table class="lab-cost" style="font-size:90%"><tr><th>block</th><th>title</th><th>cost class</th><th>estimate</th></tr>{rows}</table>'
                                    f'<div style="font-size:85%">auto: recomputed after a quiet window (about {L.AUTO_BUDGET_S} s budget PER BLOCK: an upstream edit recomputes every block below it, so a scope-1 or scope-2 edit took '
                                    f'about 3-5 s until all nine figures were current on a loaded machine, EMPIRICAL); run: only on Run / Run all</div>')
            return s

    # ------------------------------------------------------------------ actions
    def start(self, run: bool = False):
        """Compute the 'auto' blocks once (the initial display); run=True also presses Run all (the 'run' blocks). The drawing of the first figures is paced like the build (`pace`)."""
        with self._paced():
            self.ctrl.start()
            if run:
                self.run_all()
        self.refresh_status()
        return self

    def run_all(self) -> dict:
        """Compute every stale registered block in chain order (the explicit Run of the whole chain). Returns {'seconds', 'computed', 'status'}."""
        t0 = time.perf_counter()
        before = {b: self.ctrl.block_status(b) for b in self.blocks}
        with UI_LOCK:
            self.ctrl.run()
        dt = time.perf_counter() - t0
        after = {b: self.ctrl.block_status(b) for b in self.blocks}
        ran = [b for b in self.blocks if before[b] != "CURRENT" and after[b] == "CURRENT"]
        self.last_run = {"seconds": dt, "computed": tuple(ran), "status": after}
        bad = [b for b, s in after.items() if s not in ("CURRENT",)]
        self.ctrl.notify(f"Run all: {len(ran)} block(s) computed in {dt:.2f} s" + (f"; not current: {', '.join(f'{b} {after[b]}' for b in bad)}" if bad else ""), "info" if not bad else "refused")
        self.refresh_status()
        return self.last_run

    def reset(self, preset=None):
        """Global reset: the default scene of the current scale, or a preset (the operating mode is kept). Returns the StateChange."""
        with UI_LOCK:
            return self.ctrl.reset(preset)

    def set_mode(self, mode: str):
        if mode not in L.MODES:
            raise LabRefusal("mode", f"must be one of {L.MODES}, got {mode!r}")
        with UI_LOCK:
            return self.store.set("mode", mode)

    def load_preset(self, name: str, mode=None):
        """Load a preset of lab_core. The operating mode is kept unless `mode` ('integrated' | 'isolated') is given."""
        if name not in L.preset_names():
            raise LabRefusal("preset", f"unknown preset {name!r}")
        if mode is not None and mode not in L.MODES:
            raise LabRefusal("mode", f"must be one of {L.MODES}, got {mode!r}")
        with UI_LOCK:
            ch = self.store.replace(U.dataclasses_replace_mode(L.preset_state(name), mode or self.store.state.mode))
            self.ctrl.notify(f"preset {name} loaded", "info")
            return ch

    def load_reference(self, kind: str, run=None):
        """The 0.2 Hz reference experiment with waveform `kind` ('cw', 'sawtooth', 'triangle', 'sfcw'): load the laboratory-class preset in INTEGRATED mode (the reference is an experiment
        with the learner's own upstream blocks: in isolated mode the canonical upstream is a sawtooth, which the CW and SFCW estimators refuse; the switch is announced) and, when `run`
        (default: the 'run after loading' box), press Run all. Returns the preset name."""
        if kind not in REFERENCE_PRESETS:
            raise LabRefusal("kind", f"must be one of {tuple(REFERENCE_PRESETS)}, got {kind!r}")
        name = REFERENCE_PRESETS[kind]
        with UI_LOCK:
            was = self.store.state.mode
            self._loading_ref = True
            try:
                self.load_preset(name, mode="integrated")
            finally:
                self._loading_ref = False
            switched = (f" The operating mode was switched from {was} to INTEGRATED: in isolated mode the canonical upstream is a sawtooth chirp, so a {kind} generator would not "
                        "reach the estimator.") if was != "integrated" else ""
            self.ref_message.value = U.chip_html("INFO", f"{kind}: preset {name} loaded. " + REFERENCE_NOTE + "." + switched)
        if (self.ref_run.value if run is None else run):
            self.run_all()
        return name

    def settle(self, rounds: int = 20) -> int:
        """Run the pending debounced updates until none is left (the manual backend of the tests; with a running event loop the updates fire by themselves). Returns the rounds used."""
        n = 0
        while not self.ctrl.debouncer.idle and n < rounds:
            self.ctrl.debouncer.flush()
            n += 1
        return n

    def show(self):
        """Display the laboratory with the guarded `lab_ui.show` (a message, never a blank cell, when widgets cannot be shown). Returns None."""
        return U.show(self.widget, report=self.env)

    def plot_views(self) -> dict:
        """{plot id: FigureView} of every figure of every scope panel that has been built (for inspection)."""
        out = {}
        for p in self.panels.values():
            for v in U.panel_figure_views(p):
                if getattr(v, "name", None):
                    out[v.name] = v
        return out


def build_app(**kw) -> LabApp:
    """`LabApp(**kw)`, started: the 'auto' blocks are computed (`start(run=False)`)."""
    app = LabApp(**kw)
    return app.start()


__all__ = ["LABEL", "APP_VERSION", "LabApp", "build_app", "REFERENCE_PRESETS", "REFERENCE_NOTE", "APP_TAB_TITLES", "TAB_BLOCKS", "MODE_NOTES", "UNITS", "KINDS", "CONVENTIONS",
           "VALIDITY_NOTE", "WidgetPacer", "resolve_pace", "widget_pacing_active", "why_unchanged", "CURRENT_CONFIGURATION", "PACE_NOTE", "PACE_BATCH", "PACE_PAUSE_S",
           "AppChainRunner", "PropagationKeyedCache", "repair_rail", "display_refusal", "legal_value"]
