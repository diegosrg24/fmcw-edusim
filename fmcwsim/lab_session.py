"""Phase A / A2a - SESSION layer of the FMCW EduSim laboratory (fmcwsim/lab_session.py). SYNTHETIC.

NO scientific computation lives here. This module owns what a learner keeps of a session, through the experiments layer of `lab_core` (Trace / Scalar / Experiment / snapshot /
compare / export_experiment / load_npz):

* SAVE / LOAD of the CONFIGURATION as JSON (`config_to_json` / `config_from_json`): the serialised `LabState` (strict, versioned: `LabState.from_dict` refuses unknown / missing
  fields), the per-block configuration hashes and a whole-configuration hash, the SYNTHETIC label, the package provenance. A load RECOMPUTES the hashes and refuses a document whose
  stored hashes differ (edited by hand, or written by a build whose hashing differs) with the named parameter; a loaded state reproduces the saved hashes bit for bit.
* SNAPSHOTS of the displayed configuration with the CURRENT traces and the numeric derived
  quantities of the CURRENT block results (`BlockOut.scalars`). Nothing obsolete is snapshotted: a STALE trace or block is listed as excluded in the report and the experiment notes.
* COMPARISON of two snapshots (`lab_core.compare`): the parameter diff, the blocks that differ, the scalar differences and the common traces overlaid (with their difference when the
  sample grids are identical; interpolation only on an explicit request and then labelled).
* EXPORT (`lab_core.export_experiment`): `<stem>.npz` / `.csv` / `.json` with metadata and the SYNTHETIC label; the widget panel writes them to a directory and offers a download link
  (data URI) for each file, and in Google Colab the `files.download` call (PENDING: not testable here).

`Session` is the widget-free model; `SessionPanel` its ipywidgets view (tags session:*). Public API: Session, SessionPanel, LoadedConfig, CollectReport, ExperimentLibrary,
config_hash, config_to_json, config_from_json, collect_results, comparison_html, comparison_spec, download_link_html, canonical_inactive, inactive_leftovers,
ENGINE_STRICT_INACTIVE, scalar_blocks_changed, CONFIG_FORMAT.
Notes: build_lab/A2a/IMPLEMENTATION_NOTES.md. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT TESTED here (PENDING).
"""
from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import lab_chain as C
from . import lab_core as L
from . import lab_oscilloscope as O
from . import lab_ui as U
from .lab_core import LabRefusal
from .lab_view_a import UI_LOCK

try:
    import ipywidgets as W
except ImportError:                                    # pragma: no cover
    W = None

LABEL = "SYNTHETIC"
SESSION_VERSION = "lab-session/1"
CONFIG_FORMAT = "fmcw-lab-config/1"
MAX_EXPERIMENTS = 12
MAX_LINK_BYTES = 6_000_000
MAX_DIFF_ROWS = 200
EXPORT_FORMATS = ("npz", "csv", "json")
UNITS = MappingProxyType({"x": "SI base unit of the trace", "y": "SI base unit of the trace", "hash": "1 (SHA-256 hex)", "bytes": "byte"})
KINDS = MappingProxyType({"configuration": "parameter set (a serialised LabState)", "snapshot": "copy of the CURRENT traces and scalars of the displayed configuration",
                          "comparison": "parameter diff + scalar differences + trace differences (identical grids, or an explicit labelled interpolation)", "export": "files npz / csv / json"})
CONVENTIONS = MappingProxyType({
    "signs": L.CONVENTIONS["signs"], "oscillation": L.CONVENTIONS["oscillation"],
    "hashes": "per-block configuration hashes (lab_core.block_hashes) and config_hash = SHA-256 over mode, scale and the nine block hashes; a loaded configuration must reproduce them",
    "snapshots": "only CURRENT results are snapshotted; stale traces / blocks are listed as excluded; the simulated ground truth keeps its kind 'ground_truth' and is never an estimator input",
    "resampling": "none by default (identical grids subtract directly); interpolation only with allow_interpolation=True and then labelled 'interpolated_linear'"})
VALIDITY_NOTE = ("SYNTHETIC. A saved configuration or an exported file documents a SIMULATION: nothing in it is a laboratory measurement or a certified bound. Laboratory values are EXAMPLES or "
                 "UNKNOWN (only the 0.2 Hz oscillation frequency is the researcher's case). Real Colab / ipywidgets 7.7.1: PENDING.")

SESSION_PLOT_TEXT = U.PlotText(
    "session.compare", "Comparison of two experiments",
    question="What changed in the signals when I changed the configuration, and where do the two experiments agree?",
    axes_units=("x: the common axis of the chosen trace in both experiments (seconds, hertz, metres ...); the same unit is required.",
                "y: the unit of the trace; the difference B - A has the same unit."),
    amplitude_color="Curve A, curve B and (when both share exactly the same samples) the difference B - A; colours are those of the trace names.",
    method=("Both curves are the snapshot copies of the traces that the scopes had drawn for the two configurations; `lab_core.compare` subtracts them only on an identical grid.",
            "With 'allow interpolation' B is interpolated linearly onto the grid of A over the overlap and the status says so; nothing is interpolated otherwise."),
    patterns="A difference that is zero everywhere says the changed parameters do not reach this trace; a difference that grows downstream shows the propagation of the change through the chain.",
    artifacts="Different record lengths or sampling rates give different grids (NOT_ALIGNED unless interpolated); an interpolated difference carries the interpolation error of the linear model.",
    conclusions=("Valid: which traces and scalars changed, by how much, for these two SYNTHETIC configurations.",
                 "Unsupported: any statement about hardware; any extrapolation beyond the compared parameters; a difference computed from a STALE snapshot (those are excluded by construction)."))


# ====================================================================================================== configuration documents (pure)
# The inactive fields that the chain runner PASSES ON to an engine function that REFUSES them: lab_core's hash ignores an inactive field, the engine does not. Found by sweeping EVERY
# block field that has a `when` condition (about 200 field / gate combinations, build_lab/A2a/scripts/sweep_inactive.py, run against lab_chain.ChainRunner up to B9): with the field
# inactive and at a legal non-default value, the statuses and arrays of all nine blocks equal those of the default EXCEPT for the fields below (and for dsp.iq_imbalance_correction,
# which lab_core.validate refuses for every route, so its status never depends on the history). The scaled scene's own values (a 4000 Hz bandwidth under a CW generator, ...) are inactive
# fields too and MUST survive a trip through another waveform: only these fields are returned to their default.
ENGINE_STRICT_INACTIVE = MappingProxyType({
    "if_chain.period_s": "ext_if.propagate: initial_state 'rest' takes no x0, x0_bound_v or period_s (ValueError); lab_core.validate checks only the opposite case (periodic without a period)"})


def inactive_leftovers(state, fields=None) -> tuple:
    """The paths among `fields` (default: ENGINE_STRICT_INACTIVE) whose field is INACTIVE (its `when` condition is not met: the hash ignores it) but holds something other than the class
    default, e.g. `if_chain.period_s = 1.5` once `if_chain.initial_state` went back to 'rest'."""
    if not isinstance(state, L.LabState):
        raise LabRefusal("state", "must be a LabState")
    out = []
    for path in (ENGINE_STRICT_INACTIVE if fields is None else fields):
        attr, name = path.split(".", 1)
        obj = getattr(state, attr)
        f = next(x for x in dataclasses.fields(obj) if x.name == name)
        if not obj.is_active(name) and getattr(obj, name) != f.default:
            out.append(path)
    return tuple(out)


def canonical_inactive(state, fields=None):
    """The state with the inactive engine-strict fields (see ENGINE_STRICT_INACTIVE / `inactive_leftovers`) at their class default. The block hashes of the result are EQUAL to those of
    `state` (the hash ignores inactive fields; a state whose hashes would move is returned unchanged), so nothing downstream is invalidated; what changes is what the engine receives: a
    period typed while the initial state was 'periodic' is passed on by the chain runner after the initial state went back to 'rest', and the engine REFUSES it, so the same hash would be
    CURRENT in the session that computed it earlier and REFUSED in a fresh one (and after Save / Load). Keeping the leftover out of the state makes the status a function of the displayed
    hash only."""
    paths = inactive_leftovers(state, fields)
    if not paths:
        return state
    try:
        new = L.set_fields(state, {p: _default_of(p) for p in paths})
    except LabRefusal:
        return state
    if L.block_hashes(new) != L.block_hashes(state):
        return state
    return new


def _default_of(path: str):
    attr, name = path.split(".", 1)
    cls = L.BLOCK_CLASSES.get(attr) or L.RecordParams
    return next(f.default for f in dataclasses.fields(cls) if f.name == name)


def config_hash(state) -> str:
    """The whole-configuration hash: SHA-256 (hex, 64) over the mode, the scale and the nine block hashes (lab_core.block_hashes)."""
    if not isinstance(state, L.LabState):
        raise LabRefusal("state", "must be a LabState")
    bh = L.block_hashes(state)
    return hashlib.sha256("|".join([state.mode, state.scale] + [bh[b] for b in L.BLOCKS]).encode("utf-8")).hexdigest()


def config_to_dict(state, *, name: str = "", notes: str = "") -> dict:
    """The JSON-able configuration document (no clock, no path: deterministic). Inactive fields holding a leftover are saved at their defaults (`canonical_inactive`: the hashes are the
    same; `inactive_reset` lists the paths), so a fresh session that loads the document computes exactly what the saving session displayed."""
    from . import provenance as _pv
    d = dict(_pv.describe())
    d.pop("path", None)
    canon = canonical_inactive(state)
    reset = inactive_leftovers(state) if canon is not state else ()
    state = canon
    return {"format": CONFIG_FORMAT, "label": LABEL, "certified": False, "name": str(name), "notes": str(notes), "lab_state_version": L.LAB_STATE_VERSION,
            "hash_version": L.HASH_VERSION, "package": d, "state": state.to_dict(), "block_hashes": dict(L.block_hashes(state)), "config_hash": config_hash(state),
            "inactive_reset": list(reset), "validity_note": VALIDITY_NOTE}


def config_to_json(state, *, name: str = "", notes: str = "") -> str:
    return json.dumps(config_to_dict(state, name=name, notes=notes), sort_keys=True, indent=1, allow_nan=False)


@dataclass(frozen=True)
class LoadedConfig:
    state: object
    name: str
    notes: str
    block_hashes: MappingProxyType
    config_hash: str
    package: MappingProxyType


def config_from_json(text) -> LoadedConfig:
    """Parse and VERIFY a configuration document. Raises LabRefusal with the named parameter: json (not valid JSON), format, label, lab_state_version, hash_version, state (strict
    LabState.from_dict), block_hashes / config_hash (the recomputed hashes of the loaded state differ from the stored ones)."""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8")
    try:
        d = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise LabRefusal("json", f"the document is not valid JSON: {exc}") from exc
    if not isinstance(d, dict):
        raise LabRefusal("json", "the document must be a JSON object")
    if d.get("format") != CONFIG_FORMAT:
        raise LabRefusal("format", f"not a laboratory configuration (format {d.get('format')!r}, expected {CONFIG_FORMAT!r})")
    if d.get("label") != LABEL:
        raise LabRefusal("label", f"the document label must be {LABEL!r}")
    if d.get("lab_state_version") != L.LAB_STATE_VERSION:
        raise LabRefusal("lab_state_version", f"written by state version {d.get('lab_state_version')!r}; this build reads {L.LAB_STATE_VERSION!r}")
    if d.get("hash_version") != L.HASH_VERSION:
        raise LabRefusal("hash_version", f"hashes written with {d.get('hash_version')!r}; this build uses {L.HASH_VERSION!r}: the identity of the configuration cannot be verified")
    if "state" not in d:
        raise LabRefusal("state", "missing")
    state = L.LabState.from_dict(d["state"])
    bh = dict(L.block_hashes(state))
    stored = d.get("block_hashes")
    if stored != bh:
        bad = sorted(b for b in L.BLOCKS if not isinstance(stored, dict) or stored.get(b) != bh[b])
        raise LabRefusal("block_hashes", f"the stored block hashes of {bad} differ from the hashes of the loaded configuration (the document was edited, or written by a different build)")
    if d.get("config_hash") != config_hash(state):
        raise LabRefusal("config_hash", "the stored configuration hash differs from the hash of the loaded configuration")
    return LoadedConfig(canonical_inactive(state), str(d.get("name", "")), str(d.get("notes", "")), MappingProxyType(bh), config_hash(state), MappingProxyType(dict(d.get("package") or {})))


def save_config(state, directory, stem: str, *, name: str = "", notes: str = "") -> Path:
    """Write `<directory>/<stem>.labconfig.json`; the stem is validated like lab_core.export_experiment (no path separators)."""
    _check_stem(stem)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    p = directory / f"{stem}.labconfig.json"
    p.write_text(config_to_json(state, name=name or stem, notes=notes), encoding="utf-8")
    return p


def load_config(path) -> LoadedConfig:
    p = Path(path)
    if not p.is_file():
        raise LabRefusal("path", f"no such file: {p}")
    return config_from_json(p.read_text(encoding="utf-8"))


def _check_stem(stem):
    if not isinstance(stem, str) or not stem or not all(c.isalnum() or c in "-_." for c in stem) or stem.startswith(".") or ".." in stem:
        raise LabRefusal("stem", "must be 1 or more characters of letters, digits, '-', '_' or '.' (no path separators, no leading dot, no '..')")


def safe_stem(text: str, default: str = "experiment") -> str:
    s = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(text or ""))
    s = s.strip("._") or default
    return s[:80]


# ====================================================================================================== collecting CURRENT results (pure)
@dataclass(frozen=True)
class CollectReport:
    """What `collect_results` gathered: the lab_core items, the blocks whose scalars were taken, what was EXCLUDED because it is not current, and what is NOT DRAWN (a plot of a CURRENT
    block that has no registered trace: never a silent omission)."""
    items: tuple
    n_traces: int
    n_scalars: int
    blocks: tuple
    excluded: tuple              # (what, name, reason)
    config_hash: str
    not_drawn: tuple = ()        # (block, plot_id) of the plots of the CURRENT blocks that registered no trace
    n_plots: int = 0             # plots of the CURRENT blocks (0 when the caller did not give the plot lists)

    @property
    def text(self) -> str:
        ex = "; ".join(f"{w} {n}: {r[:60]}" for w, n, r in self.excluded[:3]) + (" ..." if len(self.excluded) > 3 else "")
        nd = ", ".join(f"{b} {p}" for b, p in self.not_drawn[:4]) + (" ..." if len(self.not_drawn) > 4 else "")
        return (f"{self.n_traces} traces, {self.n_scalars} scalars of blocks {', '.join(self.blocks) or 'none'}; configuration {self.config_hash[:12]}"
                + (f"; EXCLUDED as not current ({len(self.excluded)}): {ex}" if self.excluded else "")
                + (f"; NOT DRAWN, no trace to snapshot ({len(self.not_drawn)} of {self.n_plots} plots of the current blocks; each is an image or map without a line trace, has no data for this configuration, or was never drawn): {nd}" if self.not_drawn else ""))


def collect_results(controller, watch, *, osc=None, only_selected: bool = False, plots=None) -> CollectReport:
    """The Trace / Scalar items of the DISPLAYED configuration, CURRENT only. Scalars: `BlockOut.scalars()` of every CURRENT cached block result (the lab's own derived quantities,
    SI units, kinds kept). Traces: the registered traces whose `RegistryWatch` status is CURRENT (all of them, or only those the oscilloscope has selected), stored as DISPLAYED (the view
    transform applied: `lab_oscilloscope.displayed_trace`; the name says it). A trace or block that is not current is listed in `excluded` with the reason. `plots` = {block: plot ids}
    (the scope panels' plots): every plot of a CURRENT block that registered no trace is listed in `not_drawn` (the snapshot then says that it is incomplete and why)."""
    with UI_LOCK:
        state = controller.state
        items, excl, blocks = [], [], []
        used = set()

        def uniq(n):
            return O.unique_name(O._safe_name(n), used)

        for b in L.BLOCKS:
            e = controller.cache.get(b, state)
            if e is None:
                if controller.cache.latest(b) is not None:
                    excl.append(("block", b, "its latest result belongs to another configuration (STALE)"))
                continue
            res = e.result
            if not isinstance(res, C.BlockOut) or res.status != "EVALUATED":
                continue
            blocks.append(b)
            for s in res.scalars():
                items.append(L.Scalar(uniq(s.name), s.value, s.unit, s.block, s.kind))
        n_sc = len(items)
        not_drawn, n_plots = [], 0
        if only_selected:
            if osc is None:
                raise LabRefusal("osc", "only_selected needs the oscilloscope")
            ents = {e.key: e for e in controller.registry.entries()}
            picked = []
            for k in osc.selection:
                t = osc.transform_of(k)
                e = ents.get(k)
                if e is None:
                    excl.append(("trace", k, "no longer registered (MISSING)"))
                else:
                    picked.append((e, t))
        else:
            picked = [(e, "as_displayed") for e in controller.registry.entries()]
            if plots:
                have = {(e.block, (e.plot_id or "").split("#")[0]) for e in controller.registry.entries()}
                for b in blocks:
                    for pid in plots.get(b, ()):
                        n_plots += 1
                        if (b, pid) not in have:
                            not_drawn.append((b, pid))
        for e, t in picked:
            st, why = watch.entry_status(e)
            if st != "CURRENT":
                excl.append(("trace", e.key, why))
                continue
            prev = bool(getattr(watch, "preview_reason", lambda _e: "")(e))          # a THEORY PREVIEW (scope 7 without a chain result) is never stored under the name of a chain result
            tr = O.displayed_trace(e, uniq(O.trace_name(e, t, preview=prev)), t)
            items.append(tr)
        n_tr = len(items) - n_sc
        return CollectReport(tuple(items), n_tr, n_sc, tuple(blocks), tuple(excl), config_hash(state), tuple(not_drawn), n_plots)

# ====================================================================================================== comparison helpers (pure)
_TD = '<td style="padding:2px 14px 2px 0">'
_TH = '<th align="left" style="padding:2px 14px 2px 0">'


def _pad(html: str) -> str:
    """Cell padding for the small tables of the tab (inline styles: the HTML widget has no stylesheet of its own)."""
    return html.replace("<td>", _TD).replace("<th>", _TH)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.9g}"
    return str(v)


def scalar_blocks_changed(cmp, a=None, b=None) -> tuple:
    """The blocks that own a scalar whose value differs between the experiments although the block's configuration HASH is the same (`cmp.blocks_changed` lists the hashes only): scope 2
    also depends on the propagation speed, the delay model and the targets' angles, which its hash does not read (lab_core hashes them under B3 / B4), so a change of
    `propagation.c_mps` moves scope-2 numbers and not its hash. Needs the two experiments (the scalars carry their block)."""
    if a is None or b is None:
        return ()
    blk = {n: s.block for n, s in a.scalars.items() if s.block}
    out = {blk[n] for n, (_, _, d, _) in cmp.scalar_diff.items() if d != 0 and blk.get(n)}
    return tuple(x for x in L.BLOCKS if x in out and x not in cmp.blocks_changed)


def comparison_html(cmp: "L.Comparison", a=None, b=None) -> str:
    """The comparison as html: blocks changed, parameter differences (capped), scalar differences, trace statuses, names present in one experiment only. With the two experiments `a`, `b`
    the blocks whose scalars differ although their hash does not are named too."""
    esc = U._esc
    parts = [f'<div class="lab-compare" data-a="{esc(cmp.a)}" data-b="{esc(cmp.b)}"><b>{esc(cmp.a)}</b> (A) versus <b>{esc(cmp.b)}</b> (B)']
    parts.append(f'<p>blocks whose configuration hash differs: <b data-role="blocks">{esc(", ".join(cmp.blocks_changed) or "none (identical configuration)")}</b></p>')
    extra = scalar_blocks_changed(cmp, a, b)
    if extra:
        parts.append(f'<p>blocks whose numbers differ although their own hash does not (they read a parameter that the hash keeps under another block): <b data-role="blocks-coupled">{esc(", ".join(extra))}</b></p>')
    rows = "".join(f'<tr><td><code>{esc(d.path)}</code></td><td>{esc(_fmt(d.a))}</td><td>{esc(_fmt(d.b))}</td></tr>' for d in cmp.param_diff[:MAX_DIFF_ROWS])
    more = f"<p>... {len(cmp.param_diff) - MAX_DIFF_ROWS} more differences not shown</p>" if len(cmp.param_diff) > MAX_DIFF_ROWS else ""
    parts.append(f'<p>parameter differences: <b data-role="n-params">{len(cmp.param_diff)}</b></p>'
                 + (f'<table class="lab-diff-params" style="font-size:90%"><tr><th>parameter</th><th>A</th><th>B</th></tr>{rows}</table>{more}' if rows else ""))
    srows = "".join(f'<tr data-name="{esc(n)}"><td><code>{esc(n)}</code></td><td>{esc(_fmt(a))}</td><td>{esc(_fmt(b))}</td><td><b>{esc(_fmt(d))}</b></td><td>{esc(u)}</td></tr>'
                    for n, (a, b, d, u) in list(cmp.scalar_diff.items())[:MAX_DIFF_ROWS] if d != 0)
    parts.append(f'<p>scalars that differ: <b data-role="n-scalars">{sum(1 for v in cmp.scalar_diff.values() if v[2] != 0)}</b> of {len(cmp.scalar_diff)} common</p>'
                 + (f'<table class="lab-diff-scalars" style="font-size:90%"><tr><th>quantity</th><th>A</th><th>B</th><th>B - A</th><th>unit</th></tr>{srows}</table>' if srows else ""))
    trs = "".join(f'<tr data-name="{esc(n)}" data-status="{esc(t.status)}"><td><code>{esc(n)}</code></td><td>{esc(t.status)}</td><td>{esc(t.note)}</td></tr>' for n, t in list(cmp.traces.items())[:MAX_DIFF_ROWS])
    parts.append(f'<p>common traces: <b data-role="n-traces">{len(cmp.traces)}</b></p>' + (f'<table class="lab-diff-traces" style="font-size:90%"><tr><th>trace</th><th>status</th><th>note</th></tr>{trs}</table>' if trs else ""))
    if cmp.only_in_a or cmp.only_in_b:
        parts.append(f'<p>only in A: {len(cmp.only_in_a)}; only in B: {len(cmp.only_in_b)} (not compared)</p>')
    parts.append("</div>")
    return _pad("".join(parts))


def comparison_spec(a, b, cmp, trace_name: str, *, mode: str = "overlay", transform: str = ""):
    """(FigureSpec, notes) overlaying the trace `trace_name` of experiments A and B (and their difference when the status is identical_grid / interpolated_linear). Refuses with a named
    parameter: trace (not common), status (NOT_ALIGNED: pass allow_interpolation=True to `compare`)."""
    if trace_name not in cmp.traces:
        raise LabRefusal("trace", f"{trace_name!r} is not a common trace of the two experiments (common: {sorted(cmp.traces)[:8]}...)")
    tc = cmp.traces[trace_name]
    ta, tb = a.traces[trace_name], b.traces[trace_name]
    tf = transform or ("abs" if np.iscomplexobj(ta.y) or np.iscomplexobj(tb.y) else "real")
    items = [(f"A {a.name}: {trace_name}", ta, tf, False), (f"B {b.name}: {trace_name}", tb, tf, False)]
    notes = []
    if tc.status == "NOT_ALIGNED":
        notes.append("the sample grids differ: each curve is drawn on its own grid and NO difference is formed (tick 'allow interpolation' to subtract on A's grid)")
    else:
        d = np.asarray(tc.diff)
        x = np.asarray(tc.x)
        mag = bool(np.iscomplexobj(d))
        dv = np.abs(d) if mag else d
        items.append((f"|B - A|: {trace_name}" if mag else f"B - A: {trace_name}", L.Trace("diff", x, dv, ta.x_unit, ta.y_unit, ta.block, "deterministic_value"), "real", False))
        notes.append(f"difference computed on the {tc.status.replace('_', ' ')} grid: {tc.note}")
        if mag:
            notes.append("the trace is complex: curves A and B are drawn as |y| and the third curve is the magnitude of the complex difference |B - A| (not the difference of the two magnitudes)")
    spec, n2 = O.build_overlay_spec(items, mode=mode, title=f"Comparison of {trace_name}: A {a.name} / B {b.name}", plot_id="session.compare", xlabel="x")
    return spec, tuple(notes) + tuple(n2)


def download_link_html(path, label: str = "", *, max_bytes: int = MAX_LINK_BYTES) -> str:
    """An <a download> element with the file embedded as a data URI (works in Jupyter / Lab; the file is also on disk), or a note when the file is larger than `max_bytes`."""
    p = Path(path)
    size = p.stat().st_size
    name = p.name
    if size > max_bytes:
        return f'<span data-file="{U._esc(name)}">{U._esc(name)} ({size} bytes): too large for an inline link; the file is on disk at {U._esc(str(p))}</span>'
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return (f'<a class="lab-download" style="color:#0b4f8a;text-decoration:underline" data-file="{U._esc(name)}" download="{U._esc(name)}" href="data:application/octet-stream;base64,{b64}">'
            f'{U._esc(label or name)}</a> <span style="font-size:85%;color:#555">({size} bytes)</span>')


def colab_download(path) -> tuple:
    """(ok, message): `google.colab.files.download(path)` when running in Colab (PENDING: not testable here); otherwise a message, never a silent no-op."""
    mod = sys.modules.get("google.colab")
    if mod is None:
        return False, "not running in Google Colab: use the download links, or copy the file from the working directory"
    try:
        from google.colab import files                           # noqa: PLC0415 - exists only in Colab
        files.download(str(path))
        return True, f"download of {Path(path).name} requested (Colab)"
    except Exception as exc:
        return False, f"Colab download failed: {type(exc).__name__}: {exc}"


# ====================================================================================================== experiments library + model
class ExperimentLibrary:
    """Named experiments (lab_core.Experiment), at most MAX_EXPERIMENTS (a LabRefusal names the limit). Insertion ordered."""

    def __init__(self, max_items: int = MAX_EXPERIMENTS):
        self._items = {}
        self.max_items = max_items

    def names(self) -> tuple:
        return tuple(self._items)

    def __contains__(self, name):
        return name in self._items

    def __len__(self):
        return len(self._items)

    def get(self, name: str):
        if name not in self._items:
            raise LabRefusal("experiment", f"no experiment named {name!r} (known: {list(self._items)})")
        return self._items[name]

    def add(self, exp, replace: bool = False):
        if exp.name in self._items and not replace:
            raise LabRefusal("name", f"an experiment named {exp.name!r} exists: choose another name")
        if exp.name not in self._items and len(self._items) >= self.max_items:
            raise LabRefusal("experiments", f"at most {self.max_items} experiments are kept: remove one first")
        self._items[exp.name] = exp
        return exp

    def remove(self, name: str):
        self.get(name)
        del self._items[name]

    def clear(self):
        self._items.clear()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Session:
    """The widget-free session model of one laboratory: configuration save / load, snapshots, comparison, restore, export. `controller` is the lab_ui.LabController (the shared store and
    cache), `watch` the lab_oscilloscope.RegistryWatch (provenance of the traces), `osc` the Oscilloscope (optional, for `only_selected`). `puller(block, plot_id)` redraws one plot of a
    hidden scope; `loader(blocks)` draws EVERY plot of the scopes of `blocks` (what 'Register all plots' does) and `plots()` returns {block: plot ids}: with both, a snapshot or an export
    first draws the plots of the CURRENT blocks, so it holds every trace of the displayed configuration whatever tabs were opened (a scope withdraws the figures of its hidden tabs after
    an edit); without them what is not registered is simply absent, and `CollectReport.not_drawn` says so only when `plots` is given."""

    def refresh_figures(self) -> tuple:
        """Ask the scope panels (through `puller(block, plot_id)`) to redraw every registered figure that is not CURRENT while its block IS current: a lazy hidden scope redraws only its open
        tab, so a snapshot taken right after an edit would otherwise leave the other tabs out as STALE. Returns the (block, plot_id) pairs requested."""
        if self.puller is None:
            return ()
        done, seen = [], set()
        with UI_LOCK:
            for e in list(self.controller.registry.entries()):
                if not e.block or (e.block, e.plot_id) in seen or self.watch.entry_status(e)[0] == "CURRENT":
                    continue
                if self.controller.block_status(e.block) != "CURRENT":
                    continue
                seen.add((e.block, e.plot_id))
                try:
                    if self.puller(e.block, e.plot_id):
                        done.append((e.block, e.plot_id))
                except Exception:                                   # the trace stays STALE and is listed as excluded: never silent
                    pass
        return tuple(done)

    def ensure_drawn(self) -> int:
        """Draw every plot of the scopes whose block is CURRENT (`loader`), so that the registry holds the traces of the whole displayed configuration: after an edit a scope withdraws
        the figures of its hidden tabs and draws them again only when opened. Returns the number of plots drawn (0 without a loader). Costs one drawing of each plot of the current scopes."""
        if self.loader is None:
            return 0
        with UI_LOCK:
            cur = tuple(b for b in L.BLOCKS if self.controller.block_status(b) == "CURRENT")
            return int(self.loader(cur) or 0) if cur else 0

    def _prepare(self):
        self.ensure_drawn()
        self.refresh_figures()

    def _collect(self, only_selected: bool):
        return collect_results(self.controller, self.watch, osc=self.osc, only_selected=only_selected, plots=self.plots() if self.plots is not None else None)

    def __init__(self, controller, watch, *, osc=None, library=None, clock=None, directory="lab_exports", puller=None, loader=None, plots=None):
        self.puller = puller
        self.loader = loader
        self.plots = plots
        self.controller = controller
        self.watch = watch
        self.osc = osc
        self.library = library if library is not None else ExperimentLibrary()
        self.clock = clock if clock is not None else _utc_now
        self.directory = Path(directory)
        self.last_report = None

    @property
    def state(self):
        return self.controller.state

    # ---- configuration
    def config_json(self, name: str = "", notes: str = "") -> str:
        return config_to_json(self.state, name=name, notes=notes)

    def save_config(self, stem: str, directory=None, *, name: str = "", notes: str = "") -> Path:
        return save_config(self.state, directory if directory is not None else self.directory, stem, name=name, notes=notes)

    def apply_config(self, loaded: LoadedConfig):
        """Replace the laboratory configuration by a loaded one (through the shared store: every scope updates). Returns the StateChange."""
        with UI_LOCK:
            ch = self.controller.store.replace(loaded.state)
            self.controller.notify(f"configuration {loaded.name or loaded.config_hash[:12]} loaded", "info")
            return ch

    def load_config_text(self, text):
        loaded = config_from_json(text)
        return loaded, self.apply_config(loaded)

    def load_config_file(self, path):
        loaded = load_config(path)
        return loaded, self.apply_config(loaded)

    # ---- snapshots
    def take_snapshot(self, name: str, notes: str = "", *, only_selected: bool = False, replace: bool = False):
        """Snapshot the displayed configuration with the CURRENT traces / scalars. Returns the lab_core.Experiment (also stored in the library)."""
        with UI_LOCK:
            if not isinstance(name, str) or not name.strip():
                raise LabRefusal("name", "an experiment needs a non-empty name")
            name = name.strip()
            self._prepare()
            rep = self._collect(only_selected)
            if not rep.items:
                raise LabRefusal("results", "there is nothing CURRENT to snapshot (compute the blocks first; stale results are never snapshotted). " + rep.text)
            exp = L.snapshot(name, self.state, rep.items, notes=(notes + " | " if notes else "") + rep.text, created=self.clock())
            self.library.add(exp, replace=replace)
            self.last_report = rep
            return exp

    def compare(self, a: str, b: str, *, allow_interpolation: bool = False):
        return L.compare(self.library.get(a), self.library.get(b), allow_interpolation=allow_interpolation)

    def restore(self, name: str):
        """Put the configuration of a snapshot back into the laboratory (the snapshot's own mode included)."""
        exp = self.library.get(name)
        with UI_LOCK:
            ch = self.controller.store.replace(exp.state)
            self.controller.notify(f"configuration of experiment {name!r} restored", "info")
            return ch

    # ---- export
    def export(self, name=None, directory=None, formats=EXPORT_FORMATS, *, stem=None, only_selected: bool = False) -> dict:
        """Write the experiment `name` (or a fresh snapshot of the displayed configuration when None; with `only_selected` only the traces the oscilloscope has selected) as npz / csv /
        json. Returns {format: Path}."""
        formats = tuple(formats)
        if not formats:
            raise LabRefusal("formats", "choose at least one format")
        if name is None:
            self._prepare()
            rep = self._collect(only_selected)
            if not rep.items:
                raise LabRefusal("results", "there is nothing CURRENT to export (compute the blocks first). " + rep.text)
            exp = L.snapshot(f"export_{config_hash(self.state)[:12]}", self.state, rep.items, notes=rep.text, created=self.clock())
            self.last_report = rep
        else:
            exp = self.library.get(name)
        return L.export_experiment(exp, directory if directory is not None else self.directory, stem=stem or safe_stem(exp.name), formats=formats)


# ====================================================================================================== the widget panel
class SessionPanel:
    """The 'Experiments' tab: save / load configuration, snapshots, comparison, export. Tags: session:cfg-name / cfg-notes / cfg-dir / cfg-save / cfg-file / cfg-load-file / cfg-text /
    cfg-load-text / cfg-message / cfg-link, session:snap-name / snap-notes / snap-selected / snap-take / snap-a / snap-b / snap-compare / snap-restore / snap-remove / snap-list /
    snap-message, session:cmp-interp / cmp-trace / cmp-mode / cmp-summary / cmp-message, fig:cmp:*, session:exp-select / exp-dir / exp-npz / exp-csv / exp-json / exp-run / exp-message /
    exp-links / exp-colab."""

    def __init__(self, session: Session, *, size_px=(880, 0)):
        U._need_widgets()
        self.session = session
        self.size_px = size_px
        self._quiet = 0
        self.errors = []
        self.last_comparison = None
        self.last_export = {}
        T = lambda tag_, **kw: U.tag(W.Text(layout=U._layout(width="420px"), **kw), tag_)
        B = lambda tag_, desc, **kw: U.tag(W.Button(description=desc, layout=U._layout(width=kw.pop("width", "170px")), **kw), tag_)
        D = lambda tag_, **kw: U.tag(W.Dropdown(layout=U._layout(width="420px"), **kw), tag_)
        # ---- configuration
        self.cfg_name = T("session:cfg-name", value="my-configuration", description="name", style={"description_width": "60px"})
        self.cfg_notes = T("session:cfg-notes", value="", description="notes", style={"description_width": "60px"})
        self.cfg_dir = T("session:cfg-dir", value=str(session.directory), description="folder", style={"description_width": "60px"})
        self.cfg_save = B("session:cfg-save", "Save configuration", button_style="primary", tooltip="write <folder>/<name>.labconfig.json and show it below")
        self.cfg_file = T("session:cfg-file", value="", description="file", placeholder="path of a .labconfig.json file", style={"description_width": "60px"})
        self.cfg_load_file = B("session:cfg-load-file", "Load from file", tooltip="read the file, verify its hashes, replace the configuration")
        self.cfg_text = U.tag(W.Textarea(value="", placeholder="paste a configuration document (JSON) here, or press Save to see yours", description="JSON",
                                         layout=U._layout(width="860px", height="130px"), style={"description_width": "60px"}), "session:cfg-text")
        self.cfg_load_text = B("session:cfg-load-text", "Load pasted JSON", tooltip="verify the pasted document and replace the configuration")
        self.cfg_message = U._html("", "session:cfg-message")
        self.cfg_link = U._html("", "session:cfg-link")
        # ---- snapshots
        self.snap_name = T("session:snap-name", value="experiment A", description="name", style={"description_width": "60px"})
        self.snap_notes = T("session:snap-notes", value="", description="notes", style={"description_width": "60px"})
        self.snap_selected = U.tag(W.Checkbox(value=False, description="only the traces selected in the oscilloscope", indent=False, layout=U._layout(width="360px")), "session:snap-selected")
        self.snap_take = B("session:snap-take", "Take snapshot", button_style="primary", tooltip="copy the CURRENT traces and scalars of the displayed configuration")
        self.snap_a = D("session:snap-a", options=[("(none)", "")], value="", description="A", style={"description_width": "30px"})
        self.snap_b = D("session:snap-b", options=[("(none)", "")], value="", description="B", style={"description_width": "30px"})
        self.snap_compare = B("session:snap-compare", "Compare A with B")
        self.snap_restore = B("session:snap-restore", "Restore A to the lab", tooltip="put the configuration of experiment A back into the laboratory")
        self.snap_remove = B("session:snap-remove", "Remove A")
        self.snap_list = U._html("", "session:snap-list")
        self.snap_message = U._html("", "session:snap-message")
        # ---- comparison
        self.cmp_interp = U.tag(W.Checkbox(value=False, description="allow interpolation (explicit, labelled)", indent=False, layout=U._layout(width="330px")), "session:cmp-interp")
        self.cmp_trace = D("session:cmp-trace", options=[("(compare two experiments first)", "")], value="", description="trace", style={"description_width": "60px"})
        self.cmp_mode = U.tag(W.ToggleButtons(options=list(O.MODES), value="overlay", description="layout", layout=U._layout(width="330px")), "session:cmp-mode")
        self.cmp_summary = U._html("", "session:cmp-summary")
        self.cmp_message = U._html("", "session:cmp-message")
        self.cmp_view = O.DimensionlessFigureView(name="cmp", block="", controller=None, size_px=size_px, publish=False)
        self.cmp_view.set_overlay(None, render=False)
        self._cmp_empty()
        self.cmp_expl = U.plot_explanation(SESSION_PLOT_TEXT)
        # ---- export
        self.exp_select = D("session:exp-select", options=[("(the displayed configuration)", "")], value="", description="what", style={"description_width": "60px"})
        self.exp_dir = T("session:exp-dir", value=str(session.directory), description="folder", style={"description_width": "60px"})
        self.exp_npz = U.tag(W.Checkbox(value=True, description="npz", indent=False, layout=U._layout(width="80px")), "session:exp-npz")
        self.exp_csv = U.tag(W.Checkbox(value=True, description="csv", indent=False, layout=U._layout(width="80px")), "session:exp-csv")
        self.exp_json = U.tag(W.Checkbox(value=True, description="json", indent=False, layout=U._layout(width="80px")), "session:exp-json")
        self.exp_selected = U.tag(W.Checkbox(value=False, description="only the traces selected in the oscilloscope (displayed configuration)", indent=False, layout=U._layout(width="470px")),
                                  "session:exp-selected")
        self.exp_run = B("session:exp-run", "Export", button_style="primary", tooltip="write the files (npz / csv / json with metadata and the SYNTHETIC label)")
        self.exp_colab = B("session:exp-colab", "Download (Colab)", tooltip="Google Colab only: files.download of the exported files (PENDING: not testable here)",
                           disabled="google.colab" not in sys.modules)
        self.exp_message = U._html("", "session:exp-message")
        self.exp_links = U._html("", "session:exp-links")
        head = W.HTMLMath(value="<h3>Experiments: save, snapshot, compare, export</h3><p><b>Objective.</b> Keep what you learned: save a configuration and load it back with the same hashes, "
                                "snapshot the CURRENT traces and quantities, compare two experiments (parameter differences and overlaid traces), and export the results with metadata "
                                "and the SYNTHETIC label.</p><p><b>Rules.</b> Only CURRENT results are snapshotted (obsolete ones are listed as excluded); nothing is resampled unless you "
                                "ask; every file says SYNTHETIC and certified = false.</p>")
        U.tag(head, "session:header")
        h = lambda t: W.HTML(value=f"<h4 style='margin:10px 0 2px'>{t}</h4>")
        row = lambda *c: W.HBox(list(c), layout=U._layout(flex_flow="row wrap", align_items="center"))
        self.widget = U.tag(W.VBox([
            head,
            h("1. Configuration (JSON)"), row(self.cfg_name, self.cfg_notes), row(self.cfg_dir, self.cfg_save), row(self.cfg_file, self.cfg_load_file), self.cfg_text,
            row(self.cfg_load_text), self.cfg_message, self.cfg_link,
            h("2. Snapshots"), row(self.snap_name, self.snap_notes), row(self.snap_selected, self.snap_take), self.snap_message, self.snap_list,
            row(self.snap_a, self.snap_b), row(self.snap_compare, self.snap_restore, self.snap_remove, self.cmp_interp),
            h("3. Comparison"), self.cmp_summary, row(self.cmp_trace, self.cmp_mode), self.cmp_message, self.cmp_view.widget, self.cmp_expl,
            h("4. Export"), row(self.exp_select, self.exp_dir), row(self.exp_selected), row(self.exp_npz, self.exp_csv, self.exp_json, self.exp_run, self.exp_colab), self.exp_message, self.exp_links]),
            "session:panel")
        self.cfg_save.on_click(lambda _b: self.save_config())
        self.cfg_load_file.on_click(lambda _b: self.load_file())
        self.cfg_load_text.on_click(lambda _b: self.load_text())
        self.snap_take.on_click(lambda _b: self.take_snapshot())
        self.snap_compare.on_click(lambda _b: self.compare())
        self.snap_restore.on_click(lambda _b: self.restore())
        self.snap_remove.on_click(lambda _b: self.remove())
        self.exp_run.on_click(lambda _b: self.export())
        self.exp_colab.on_click(lambda _b: self.colab())
        self.cmp_trace.observe(lambda ch: None if self._quiet else self._draw_comparison(), names="value")
        self.cmp_mode.observe(lambda ch: None if self._quiet else self._draw_comparison(), names="value")
        self.cmp_interp.observe(lambda ch: None if self._quiet else (self.compare() if self.snap_a.value and self.snap_b.value else None), names="value")
        c = session.controller
        for w in U.walk(self.widget):
            t = getattr(w, "_lab_tag", None)
            if t:
                c._tags[t] = w
        self._refresh_library()

    # ---------------------------------------------------------------- helpers
    def _err(self, widget, exc):
        """The refusal chip: a LabRefusal's text already starts with its parameter ('format: not a laboratory configuration ...'), which is then not repeated."""
        par = str(getattr(exc, "parameter", "") or type(exc).__name__)
        txt = str(exc)
        widget.value = U.chip_html("REFUSED", txt if txt.startswith(par) else f"{par}: {txt}")

    def _cmp_empty(self):
        v = self.cmp_view
        v.spec = None
        v.overlay = None
        v.image.value = U.placeholder_png(self.size_px, "no comparison yet")
        v.readout_html.value = ""
        v.checks_box.children = ()
        v.window_label.value = ""
        v._update_flag()

    def _refresh_library(self):
        with UI_LOCK:
            names = list(self.session.library.names())
            self._quiet += 1
            try:
                opts = [(n, n) for n in names] or [("(none)", "")]
                for dd in (self.snap_a, self.snap_b):
                    cur = dd.value
                    dd.options = opts
                    dd.value = cur if cur in names else (names[0] if names else "")
                if len(names) > 1 and self.snap_b.value == self.snap_a.value:
                    self.snap_b.value = names[-1] if names[-1] != self.snap_a.value else names[0]
                cur = self.exp_select.value
                self.exp_select.options = [("(the displayed configuration)", "")] + [(n, n) for n in names]
                self.exp_select.value = cur if cur in names else ""
            finally:
                self._quiet -= 1
            rows = "".join(f'<tr data-name="{U._esc(n)}"><td><b>{U._esc(n)}</b></td><td><code>{U._esc(config_hash(e.state)[:12])}</code></td><td>{U._esc(e.state.mode)}</td>'
                           f'<td>{U._esc(e.state.scale)}</td><td>{len(e.traces)}</td><td>{len(e.scalars)}</td><td>{U._esc(str(e.created or ""))}</td></tr>'
                           for n, e in ((n, self.session.library.get(n)) for n in names))
            self.snap_list.value = (_pad(f'<table class="lab-snapshots" style="font-size:90%"><tr><th>experiment</th><th>config hash</th><th>mode</th><th>scale</th><th>traces</th><th>scalars</th>'
                                         f'<th>created</th></tr>{rows}</table>') if rows else '<div style="font-size:90%">no snapshot yet</div>')

    # ---------------------------------------------------------------- configuration actions
    def save_config(self):
        with UI_LOCK:
            try:
                stem = safe_stem(self.cfg_name.value, "configuration")
                p = self.session.save_config(stem, self.cfg_dir.value or None, name=self.cfg_name.value, notes=self.cfg_notes.value)
                text = p.read_text(encoding="utf-8")
                self.cfg_text.value = text
                self.cfg_message.value = U.chip_html("INFO", f"saved {p} ({len(text)} bytes); configuration hash {config_hash(self.session.state)[:16]}")
                self.cfg_link.value = download_link_html(p, f"download {p.name}")
                return p
            except (LabRefusal, OSError) as exc:
                self._err(self.cfg_message, exc)
                return None

    def _loaded(self, fn, what):
        with UI_LOCK:
            try:
                loaded, ch = fn()
                self.cfg_message.value = U.chip_html("INFO", f"{what}: configuration {loaded.name or '(unnamed)'} loaded; hashes verified ({loaded.config_hash[:16]}); "
                                                             f"{len(ch.changed)} block(s) changed: {', '.join(ch.changed) or 'none'}")
                return loaded
            except (LabRefusal, OSError) as exc:
                self._err(self.cfg_message, exc)
                return None

    def load_file(self):
        return self._loaded(lambda: self.session.load_config_file(self.cfg_file.value), "file")

    def load_text(self):
        return self._loaded(lambda: self.session.load_config_text(self.cfg_text.value), "pasted JSON")

    # ---------------------------------------------------------------- snapshot actions
    def take_snapshot(self):
        with UI_LOCK:
            try:
                exp = self.session.take_snapshot(self.snap_name.value, self.snap_notes.value, only_selected=self.snap_selected.value)
                rep = self.session.last_report
                self._refresh_library()
                self.snap_message.value = U.chip_html("INFO" if not rep.excluded else "STALE", f"snapshot {exp.name!r}: {rep.text}")
                return exp
            except (LabRefusal, OSError) as exc:
                self._err(self.snap_message, exc)
                return None

    def remove(self):
        with UI_LOCK:
            try:
                self.session.library.remove(self.snap_a.value)
                self._refresh_library()
                self.snap_message.value = ""
            except LabRefusal as exc:
                self._err(self.snap_message, exc)

    def restore(self):
        with UI_LOCK:
            try:
                ch = self.session.restore(self.snap_a.value)
                self.snap_message.value = U.chip_html("INFO", f"configuration of {self.snap_a.value!r} restored; blocks changed: {', '.join(ch.changed) or 'none'}")
            except LabRefusal as exc:
                self._err(self.snap_message, exc)

    def compare(self):
        with UI_LOCK:
            try:
                a, b = self.snap_a.value, self.snap_b.value
                if not a or not b:
                    raise LabRefusal("experiment", "choose experiments A and B (take two snapshots first)")
                cmp = self.session.compare(a, b, allow_interpolation=self.cmp_interp.value)
                self.last_comparison = cmp
                self.cmp_summary.value = comparison_html(cmp, self.session.library.get(a), self.session.library.get(b))
                self._quiet += 1
                try:
                    names = sorted(cmp.traces)
                    cur = self.cmp_trace.value
                    self.cmp_trace.options = [(n, n) for n in names] or [("(no common trace)", "")]
                    self.cmp_trace.value = cur if cur in names else (names[0] if names else "")
                finally:
                    self._quiet -= 1
                self.cmp_message.value = ""
                self._draw_comparison()
                return cmp
            except LabRefusal as exc:
                self._err(self.cmp_message, exc)
                return None

    def _draw_comparison(self):
        with UI_LOCK:
            cmp = self.last_comparison
            name = self.cmp_trace.value
            if cmp is None or not name:
                self._cmp_empty()
                return None
            try:
                a, b = self.session.library.get(cmp.a), self.session.library.get(cmp.b)
                spec, notes = comparison_spec(a, b, cmp, name, mode=self.cmp_mode.value)
                self.cmp_view.set_spec(spec, overlay=None)
                self.cmp_message.value = '<ul style="font-size:88%;margin:2px 0">' + "".join(f"<li>{U._esc(n)}</li>" for n in notes) + "</ul>"
                return spec
            except LabRefusal as exc:
                self._cmp_empty()
                self._err(self.cmp_message, exc)
                return None

    # ---------------------------------------------------------------- export actions
    def export(self):
        with UI_LOCK:
            try:
                fmts = tuple(f for f, w in (("npz", self.exp_npz), ("csv", self.exp_csv), ("json", self.exp_json)) if w.value)
                out = self.session.export(self.exp_select.value or None, self.exp_dir.value or None, fmts, only_selected=self.exp_selected.value)
                self.last_export = out
                self.exp_message.value = U.chip_html("INFO", "exported " + ", ".join(f"{k}: {v.name} ({v.stat().st_size} bytes)" for k, v in out.items()))
                self.exp_links.value = "<br>".join(download_link_html(p, f"download {p.name}") for p in out.values())
                return out
            except (LabRefusal, OSError) as exc:
                self._err(self.exp_message, exc)
                return None

    def colab(self):
        ok = False
        msgs = []
        for p in self.last_export.values():
            o, m = colab_download(p)
            ok = ok or o
            msgs.append(m)
        if not msgs:
            msgs = ["export first"]
        self.exp_message.value = U.chip_html("INFO" if ok else "REFUSED", "; ".join(dict.fromkeys(msgs)))
        return ok


__all__ = ["LABEL", "SESSION_VERSION", "CONFIG_FORMAT", "Session", "SessionPanel", "LoadedConfig", "CollectReport", "ExperimentLibrary", "config_hash", "config_to_dict", "config_to_json",
           "config_from_json", "save_config", "load_config", "collect_results", "comparison_html", "comparison_spec", "download_link_html", "colab_download", "safe_stem", "UNITS", "KINDS",
           "CONVENTIONS", "VALIDITY_NOTE", "SESSION_PLOT_TEXT", "EXPORT_FORMATS", "MAX_EXPERIMENTS", "canonical_inactive", "inactive_leftovers", "ENGINE_STRICT_INACTIVE", "scalar_blocks_changed"]

