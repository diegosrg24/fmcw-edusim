"""FMCW EduSim desktop application - non-GUI model (Stage 6, wave 2, desktop workstream). SYNTHETIC.

This module holds every piece of logic of the desktop application that does not need a window, so that it can be
tested headless (tests/test_edusim_desktop_model.py) and reused by the command-line verification modes:

  * the TAB REGISTRY (`TABS`, `tabs_for`): one tab per notebook instrument group of the adapter fmcwsim.edusim
    (waveform / VCO, IF oscilloscope, line spectrum, display DFT, Bode, step, moving / triangle / SFCW, CW
    respiration, cascade / AC coupling, I/Q, noise PSD, realization + SNR meter, AAF / aliasing, full Stage 6
    chain). A tab offers one or more VIEWS (adapter instruments, e.g. I/Q: iq_view and image_ratio_view). A view is
    RUNNABLE only when the adapter dispatches it (`instrument in edusim.ALL_INSTRUMENTS`, through
    `edusim.run_instrument`); a tab without a runnable view is shown as NOT EVALUATED "not available in this build"
    with the adapter hook's own message. Instruments that a later adapter adds to `edusim.ALL_INSTRUMENTS` without a
    tab here get a generic tab (tolerant).
  * the PRESET FILTER (`presets_for`): the preset list of a view is `edusim.instrument_presets(instrument)` (the
    adapter refuses a preset that does not serve the instrument; the GUI never offers one).
  * the PARAMETER MAPPING (`default_raw_controls`, `parse_controls`): text / choice values of the GUI panel ->
    keyword arguments of `edusim.run_instrument`, using the adapter's own `ControlSpec` declarations (type, options,
    minimum, maximum); the engine / adapter refusals (ValueError) are passed through unchanged as refusals.
  * the EVIDENCE LABELS (`evidence_label`, `evidence_lines`): the adapter's status / kind of every plotted series
    mapped to the words shown in the GUI (CERTIFIED bound / ESTIMATED / deterministic / realization + seed / NOT
    EVALUATED ...).
  * the SELFTEST (`selftest`, `array_record`, `compare_selftests`): every preset, every runnable tab, headless,
    with the sha256 of the float64 bytes of every plotted array, its shape and a few sampled values, so that the
    frozen executable can be compared with the .venv Python bit for bit.
  * the ABOUT / CREDITS text (`about_text`, `mailto_url`) = edusim.COPYRIGHT_NOTICE verbatim.

NO PHYSICS. The application adds no equation: every number comes from fmcwsim.edusim public functions
(run_instrument, oscilloscope_display_spectrum, describe, plot, presets, controls); no direct engine call.
No tkinter / matplotlib import in this module.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

APP_NAME = "FMCW_EduSim"
APP_TITLE = "FMCW EduSim - educational FMCW radar simulator (SYNTHETIC)"
APP_VERSION = "0.1.0"
LABEL = "SYNTHETIC"
STATUS_BAR_TEXT = "SYNTHETIC - educational simulator; not a measurement"
NOT_EVALUATED = "NOT EVALUATED"
NOT_AVAILABLE = "not available in this build"
SELFTEST_SCHEMA = "fmcw_edusim_desktop.selftest/2"
SAMPLE_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)     # sampled positions (fraction of the flattened length - 1)
ARRAY_FIELDS = ("x", "y", "y_lower", "y_upper")     # Series fields that hold arrays

# Tab outcome states
OK = "ok"
UNAVAILABLE = "not_available"
REFUSED = "refused"
FAILED = "error"


def adapter():
    """The adapter module fmcwsim.edusim (imported lazily so that --help needs no engine import)."""
    from fmcwsim import edusim
    return edusim


# ------------------------------------------------------------------------------------------------- about / credits
def about_text(E=None) -> str:
    """The EXACT copyright notice of the adapter (edusim.COPYRIGHT_NOTICE), unmodified."""
    E = adapter() if E is None else E
    return E.COPYRIGHT_NOTICE


def mailto_url(E=None) -> str:
    """The mailto: URL written inside the notice (first 'mailto:' target), for the clickable link of the About box."""
    m = re.search(r"\((mailto:[^)\s]+)\)", about_text(E))
    if m is None:
        m = re.search(r"(mailto:[^\s)\]]+)", about_text(E))
    if m is None:
        raise ValueError("the copyright notice contains no mailto: link")
    return m.group(1)


def mail_address(E=None) -> str:
    return mailto_url(E)[len("mailto:"):]


# ------------------------------------------------------------------------------------------------- tab registry
@dataclass(frozen=True)
class TabSpec:
    """One instrument tab. `instruments`: the adapter instruments (VIEWS) this tab offers, in display order (the
    runnable ones are those in edusim.ALL_INSTRUMENTS; the first runnable one is the default view); `hook`: the
    adapter hook that states why the tab is not available; `source`: 'instrument' (run_instrument) or
    'display_dft' (run_instrument('if_oscilloscope') then edusim.oscilloscope_display_spectrum). `question`: what
    the tab answers (shown in its header)."""
    key: str
    title: str
    instruments: tuple
    hook: str = ""
    source: str = "instrument"
    question: str = ""


TABS = (
    TabSpec("waveform", "Waveform / VCO", ("vco_view",), "",
            question="How does the transmitted instantaneous frequency (and the VCO control voltage) evolve in time?"),
    TabSpec("oscilloscope", "IF oscilloscope", ("if_oscilloscope",), "",
            question="What does the IF voltage look like at the mixer port and after the IF filter, with its "
                     "CERTIFIED bound band and ESTIMATED fields?"),
    TabSpec("line_spectrum", "Line spectrum", ("line_spectrum",), "",
            question="Which analytic beat lines (NOT an FFT) reach the filter output, with which |H(f)|?"),
    TabSpec("display_dft", "Display DFT", ("if_oscilloscope",), "", source="display_dft",
            question="What does a DISPLAY-ONLY DFT of the filtered IF look like (resolution 1/T_obs; zero padding "
                     "adds no resolution; not an estimator)?"),
    TabSpec("bode", "Bode / group delay", ("bode",), "",
            question="Magnitude, continuous phase and group delay of the IF chain; B_n one-sided, beta_n = 2 B_n."),
    TabSpec("step", "Step / settling", ("step_response",), "",
            question="Step response of one 6.1 section and its settling times."),
    TabSpec("moving", "Moving / triangle / SFCW", ("moving_target_view",), "moving_target_view",
            question="Moving targets, triangle FMCW (up / down beats) and SFCW dwells through the IF chain (6.2b), "
                     "with the bound labelled CERTIFIED only for an unconditional certified basis."),
    TabSpec("cw_respiration", "CW respiration", ("respiration_view", "respiration_distortion"), "",
            question="CW respiration EQUIVALENT IF-node input (not an end-to-end respiratory target): output vs the "
                     "Jacobi-Anger harmonic prediction (6.2b), and LPF vs LPF + HPF distortion (6.3)."),
    TabSpec("cascade", "Cascade / AC coupling", ("cascade_propagation", "dc_block_view"), "",
            question="Time-domain propagation of a multi-section IF chain (6.3 propagate_chain) and the settling of "
                     "a DC block (HPF) after a step."),
    TabSpec("iq", "I/Q", ("iq_view", "image_ratio_view"), "",
            question="I/Q channels through two IF chains with gain / phase mismatch and offsets, and the image "
                     "rejection ratio versus frequency (6.3)."),
    TabSpec("noise_psd", "Noise PSD", ("noise_psd",), "",
            question="Output noise PSD (one-sided / two-sided, stated) and variance at a stated plane (6.4a)."),
    TabSpec("snr", "Realization + SNR meter", ("observable_view", "snr_meter"), "",
            question="One seeded noise realization (seed shown) and the filtered SNR at a stated plane (6.4b; "
                     "additive-only, never the total receiver SNR; NOT EVALUATED where it cannot be computed)."),
    TabSpec("aaf", "AAF / aliasing", ("aaf_table", "aliasing_demo_view"), "",
            question="Analog anti-alias attenuation, alias table and fold fraction at an EXAMPLE f_s (6.5); a "
                     "digital filter after sampling is NOT equivalent."),
    TabSpec("stage6", "Full Stage 6 chain", ("stage6_simulate",), "stage6_simulate",
            question="The integrated Stage 5 -> IF chain entry point (6.6 stage6.simulate)."),
)

# Display-DFT tab options (GUI-local controls; values are passed to edusim.oscilloscope_display_spectrum)
DISPLAY_DFT_CONTROLS = (("which", ("output", "input")), ("window", ("hann", "rect")))


def tabs_for(E=None) -> tuple:
    """TABS plus one generic tab for every instrument of edusim.INSTRUMENTS that no tab covers (a later adapter may
    add instruments: they become visible without a change here)."""
    E = adapter() if E is None else E
    covered = {n for t in TABS for n in t.instruments}
    extra = tuple(TabSpec(f"extra_{n}", n.replace("_", " "), (n,), "", question=f"adapter instrument {n}")
                  for n in dispatched_instruments(E) if n not in covered)
    return TABS + extra


def dispatched_instruments(E=None) -> tuple:
    """The instruments edusim.run_instrument dispatches in this build (ALL_INSTRUMENTS; a wave-1 adapter without it:
    INSTRUMENTS)."""
    E = adapter() if E is None else E
    return tuple(getattr(E, "ALL_INSTRUMENTS", getattr(E, "INSTRUMENTS", ())))


def tab_views(tab: TabSpec, E=None) -> tuple:
    """The runnable views (adapter instruments) of `tab` in this build, in display order ('' none)."""
    E = adapter() if E is None else E
    if tab.source == "display_dft" and not callable(getattr(E, "oscilloscope_display_spectrum", None)):
        return ()
    avail = dispatched_instruments(E)
    return tuple(n for n in tab.instruments if n in avail)


def tab_instrument(tab: TabSpec, E=None, view=None):
    """The adapter instrument that runs `tab` in this build: `view` when given (it must be a runnable view of the tab,
    else ValueError), otherwise the first runnable view; None = not available."""
    E = adapter() if E is None else E
    views = tab_views(tab, E)
    if view not in (None, ""):
        if view not in views:
            raise ValueError(f"tab {tab.title!r}: view {view!r} is not one of its runnable views {views}")
        return view
    return views[0] if views else None


def presets_for(instrument, E=None) -> tuple:
    """Preset names offered for `instrument`: edusim.instrument_presets(instrument) (the adapter's own list of the
    presets that serve it); a wave-1 adapter without that function: PRESET_NAMES."""
    E = adapter() if E is None else E
    fn = getattr(E, "instrument_presets", None)
    if instrument is None:
        return ()
    if fn is None:
        return tuple(E.PRESET_NAMES)
    return tuple(fn(instrument))


def is_available(tab: TabSpec, E=None) -> bool:
    return tab_instrument(tab, E) is not None


def unavailable_message(tab: TabSpec, E=None) -> str:
    """Why `tab` is NOT EVALUATED in this build. The adapter hook is CALLED without arguments: a wave-1 hook raises
    NotIntegratedError and its own message is shown; any other outcome is reported as 'not dispatched'."""
    E = adapter() if E is None else E
    head = f"{tab.title}: {NOT_EVALUATED} - {NOT_AVAILABLE}."
    fn = getattr(E, tab.hook, None) if tab.hook else None
    if fn is None:
        return f"{head} The adapter fmcwsim.edusim provides no instrument for it ({', '.join(tab.instruments)})."
    not_integrated = getattr(E, "NotIntegratedError", NotImplementedError)
    try:
        fn()
    except not_integrated as exc:
        return f"{head} Adapter message: {exc}"
    except Exception as exc:                                       # e.g. a real function that needs arguments
        return (f"{head} The adapter function {tab.hook} exists but edusim.run_instrument does not dispatch it in this "
                f"build ({type(exc).__name__}).")
    return f"{head} The adapter function {tab.hook} exists but edusim.run_instrument does not dispatch it in this build."


# ------------------------------------------------------------------------------------------------- parameter mapping
FILTER_NAMES = ("family", "order", "fc_hz", "kind", "ripple_db")


def common_controls(E=None) -> tuple:
    E = adapter() if E is None else E
    return tuple(E.CONTROLS["common"])


def instrument_controls(instrument, E=None) -> tuple:
    E = adapter() if E is None else E
    return tuple(E.CONTROLS.get(instrument, ())) if instrument else ()


def _spec_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def default_raw_controls(preset_name, instrument=None, E=None) -> dict:
    """The panel values (strings, as typed in the GUI) of a preset: common controls from edusim.preset_controls,
    instrument controls from the preset's own option of the same name (edusim.preset_controls, e.g. fs_hz, seed)
    else their ControlSpec default ('' = None = the adapter's own default). `view` (the instrument) is included
    when given."""
    E = adapter() if E is None else E
    d = E.preset_controls(preset_name)
    raw = {}
    for c in common_controls(E):
        raw[c.name] = _spec_text(d.get(c.name, c.default))
    for c in instrument_controls(instrument, E):
        raw[c.name] = _spec_text(d.get(c.name, c.default))
    if instrument:
        raw["view"] = instrument
    return raw


def _parse_one(spec, text):
    """One ControlSpec value from its text. '' -> None. Type, options and the spec's minimum / maximum are checked
    (the limits are the adapter's own declaration); everything else is validated by the adapter / engine."""
    if isinstance(text, bool) and spec.widget == "bool":
        return text
    s = "" if text is None else str(text).strip()
    if s == "" or s.lower() == "none":
        return None
    w = spec.widget
    if w == "choice":
        opts = tuple(str(o) for o in spec.options)
        if s not in opts:
            raise ValueError(f"control {spec.name}: {s!r} is not one of {opts}")
        return spec.options[opts.index(s)]
    if w == "bool":
        low = s.lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"control {spec.name}: {s!r} is not a boolean")
    if w == "int":
        if not re.fullmatch(r"[+-]?\d+", s):
            raise ValueError(f"control {spec.name}: {s!r} is not an integer")
        v = int(s)
    elif w in ("float", "float_log"):
        try:
            v = float(s)
        except ValueError:
            raise ValueError(f"control {spec.name}: {s!r} is not a number") from None
        if not math.isfinite(v):
            raise ValueError(f"control {spec.name}: {s!r} is not finite")
    else:                                                           # unknown widget kind: pass the text through
        return s
    if spec.minimum is not None and v < spec.minimum:
        raise ValueError(f"control {spec.name}: {v!r} is below the adapter minimum {spec.minimum!r}"
                         f"{(' ' + spec.unit) if spec.unit else ''}")
    if spec.maximum is not None and v > spec.maximum:
        raise ValueError(f"control {spec.name}: {v!r} is above the adapter maximum {spec.maximum!r}"
                         f"{(' ' + spec.unit) if spec.unit else ''}")
    return v


@dataclass(frozen=True)
class RunRequest:
    """What the GUI asks the adapter for: run_instrument(instrument, preset, **kwargs) (and, for the display-DFT
    tab, oscilloscope_display_spectrum(osc, **dft_kwargs))."""
    tab: str
    instrument: str
    preset: str
    kwargs: dict = field(default_factory=dict)
    dft_kwargs: dict = field(default_factory=dict)


def parse_controls(tab: TabSpec, raw: dict, E=None) -> RunRequest:
    """Map the panel values of `tab` to a RunRequest.

    Rules (recorded in build_stage6/desktop/DECISIONS_PENDING.md):
      * the instrument is the 'view' value (a runnable view of the tab; empty = the tab's first runnable view);
      * the preset comes from the 'preset' choice and must be one of presets_for(instrument) (the adapter's own
        instrument_presets list; the common ControlSpec options list only the wave-1 presets);
      * the filter controls are passed ONLY when at least one of them differs from the preset's own values
        (edusim.preset_controls); then all of family, order, fc_hz, kind, ripple_db are passed (run_instrument builds
        a single-section chain from them); otherwise none is passed and the preset chain is used unchanged;
      * family 'rc' forces order 1 (the 6.1 RC section is first order by definition; same rule as the notebook);
      * instrument options are passed only when non-empty (empty = the adapter default);
      * a type / option / adapter-limit error is a ValueError (shown as a refusal)."""
    E = adapter() if E is None else E
    instrument = tab_instrument(tab, E, str(raw.get("view", "") or "").strip() or None)
    if instrument is None:
        raise ValueError(unavailable_message(tab, E))
    specs = {c.name: c for c in common_controls(E)}
    preset_name = str(raw.get("preset", "") or "").strip()
    if preset_name == "" or preset_name.lower() == "none":
        raise ValueError("control preset: a preset must be chosen")
    allowed = presets_for(instrument, E)
    if preset_name not in allowed:
        raise ValueError(f"control preset: {preset_name!r} does not serve the instrument {instrument!r}; presets for "
                         f"it: {allowed}")
    defaults = E.preset_controls(preset_name)
    chosen = {}
    for n in FILTER_NAMES:
        if n in specs:
            v = _parse_one(specs[n], raw.get(n, ""))
            chosen[n] = defaults.get(n) if v is None else v
    if chosen.get("family") == "rc":
        chosen["order"] = 1
    changed = any(chosen.get(n) != defaults.get(n) for n in chosen)
    kwargs = dict(chosen) if changed else {}
    for c in instrument_controls(instrument, E):
        v = _parse_one(c, raw.get(c.name, ""))
        if v is not None:
            kwargs[c.name] = v
    dft = {}
    if tab.source == "display_dft":
        for n, opts in DISPLAY_DFT_CONTROLS:
            s = str(raw.get(n, opts[0]) or opts[0]).strip()
            if s not in opts:
                raise ValueError(f"control {n}: {s!r} is not one of {opts}")
            dft[n] = s
    return RunRequest(tab.key, instrument, preset_name, kwargs, dft)


# ------------------------------------------------------------------------------------------------- computation
@dataclass
class Outcome:
    """Result of one tab computation (worker thread): state OK / UNAVAILABLE / REFUSED / FAILED."""
    tab: str
    state: str
    result: object = None
    message: str = ""
    elapsed_s: float = 0.0
    request: object = None


def compute(tab: TabSpec, raw: dict, E=None) -> Outcome:
    """Run one tab through the adapter. ValueError (adapter / engine refusal) -> REFUSED with the message unchanged;
    NotIntegratedError -> UNAVAILABLE; any other exception -> FAILED. Safe to call from a worker thread (no GUI)."""
    E = adapter() if E is None else E
    t0 = time.perf_counter()
    if not is_available(tab, E):
        return Outcome(tab.key, UNAVAILABLE, None, unavailable_message(tab, E), time.perf_counter() - t0)
    not_integrated = getattr(E, "NotIntegratedError", NotImplementedError)
    req = None
    try:
        req = parse_controls(tab, raw, E)
        res = E.run_instrument(req.instrument, req.preset, **req.kwargs)
        if tab.source == "display_dft":
            res = E.oscilloscope_display_spectrum(res, **req.dft_kwargs)
        return Outcome(tab.key, OK, res, "", time.perf_counter() - t0, req)
    except not_integrated as exc:
        return Outcome(tab.key, UNAVAILABLE, None, f"{tab.title}: {NOT_EVALUATED} - {NOT_AVAILABLE}. {exc}",
                       time.perf_counter() - t0, req)
    except ValueError as exc:
        return Outcome(tab.key, REFUSED, None, f"Refused by the adapter / engine: {exc}", time.perf_counter() - t0,
                       req)
    except Exception as exc:                                        # reported, never hidden
        return Outcome(tab.key, FAILED, None, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0, req)


# ------------------------------------------------------------------------------------------------- evidence labels
_STATUS_WORDS = {
    "CERTIFIED": "CERTIFIED bound",
    "NOT_CERTIFIED": "bound, NOT CERTIFIED",
    "ESTIMATED": "ESTIMATED (no guarantee)",
    "DETERMINISTIC": "deterministic",
    "INDICATOR": "indicator (mask / flag)",
    "PARAMETER": "parameter (EXAMPLE)",
    "DISPLAY_ONLY": "display only (not an estimator)",
    "BOUND": "bound under DERIVED / ASSUMED declarations, NOT CERTIFIED",
    "REALIZATION": "realization",                                   # the seed is added by evidence_label
    "NOT_EVALUATED": NOT_EVALUATED,
}


def find_seed(result):
    """The seed stated by a result (a value whose name contains 'seed'), or None."""
    vals = getattr(result, "values", None) or {}
    for k, v in vals.items():
        if "seed" in str(k).lower():
            return v
    return None


def evidence_label(status, kind="", seed=None) -> str:
    """GUI words for one plotted quantity. A realization always shows its seed ('seed NOT STATED' if the adapter gave
    none); unknown statuses are shown as reported."""
    if str(kind) == "realization" or str(status) == "REALIZATION":
        return f"realization (seed {seed})" if seed is not None else "realization (seed NOT STATED)"
    if status is None or status in (NOT_EVALUATED, "NOT_EVALUATED"):
        return NOT_EVALUATED
    return _STATUS_WORDS.get(str(status), f"{status} (as reported by the adapter)")


def evidence_summary(result) -> list:
    """Sorted distinct GUI evidence words of a result: every plotted series AND every reported value (a value can be
    NOT EVALUATED, e.g. an SNR that includes a swept-LO converted noise, without any series)."""
    seed = find_seed(result)
    words = {evidence_label(s.status, s.kind, seed) for s in result.series}
    kinds = getattr(result, "value_kinds", {}) or {}
    for k, st in (getattr(result, "value_status", {}) or {}).items():
        words.add(evidence_label(st, kinds.get(k, ""), seed))
    return sorted(words)


def evidence_lines(result) -> list:
    """One line per plotted series: name, GUI evidence words, kind, unit and reference plane; then every value that is
    NOT EVALUATED (with its reason when the adapter gives one as text), the label and the validity note."""
    seed = find_seed(result)
    out = [f"Label: {getattr(result, 'label', LABEL)}"]
    for s in result.series:
        out.append(f"  {s.name}: {evidence_label(s.status, s.kind, seed)}  [kind {s.kind}; unit {s.y_unit}; "
                   f"plane {s.plane}]")
    vs = getattr(result, "value_status", {}) or {}
    ne = [k for k, st in vs.items() if evidence_label(st) == NOT_EVALUATED]
    if ne:
        out.append(f"Values {NOT_EVALUATED}: " + ", ".join(f"{k} = {result.values.get(k)}" for k in ne))
    planes = getattr(result, "reference_planes", {}) or {}
    if planes:
        out.append("Reference planes: " + "; ".join(f"{k}: {v}" for k, v in planes.items()))
    out.append("Validity: " + str(getattr(result, "validity_note", "")))
    return out


def outcome_text(tab: TabSpec, out: Outcome, E=None) -> str:
    """Full text shown under a tab's figure (evidence lines + the adapter's nine-item contract text)."""
    E = adapter() if E is None else E
    head = [f"{tab.title}  [{LABEL}]", f"Question: {tab.question}"]
    if out.state == OK:
        return "\n".join(head + evidence_lines(out.result) + ["", E.describe(out.result)])
    return "\n".join(head + [f"Evidence: {NOT_EVALUATED}", out.message])


# ------------------------------------------------------------------------------------------------- version info
def build_info_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "_build_info.json"
    return Path(__file__).resolve().parent / "build" / "_build_info.json"


def version_info() -> dict:
    """App version, fmcwsim version, the source fingerprint of the imported fmcwsim (fmcwsim.provenance) and, in a
    frozen build, the fingerprint recorded at build time with MATCH / MISMATCH."""
    from fmcwsim import __version__ as fv
    from fmcwsim import provenance as prov
    info = {"app": APP_NAME, "app_version": APP_VERSION, "fmcwsim_version": fv, "fmcwsim_path": str(prov.package_dir()),
            "frozen": bool(getattr(sys, "frozen", False)), "python": sys.version.split()[0],
            "numpy": np.__version__, "label": LABEL}
    try:
        info["fingerprint"] = prov.source_fingerprint()
    except (ValueError, OSError) as exc:
        info["fingerprint"] = f"UNKNOWN ({exc})"
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        info["scipy"] = "UNKNOWN"
    # a frozen build may sit inside the workspace checkout: its git revision would be the checkout's, not the build's
    # (the build's revision is in the build info), so git is not asked when frozen
    rev = {"commit": None, "dirty": None} if info["frozen"] else prov.git_revision()
    info["git_commit"], info["git_dirty"] = rev.get("commit"), rev.get("dirty")
    bi = None
    p = build_info_path()
    if p.is_file():
        try:
            bi = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            bi = {"error": "unreadable build info"}
    info["build_info"] = bi
    exp = (bi or {}).get("fingerprint") if isinstance(bi, dict) else None
    info["fingerprint_matches_build"] = None if exp is None else (exp == info["fingerprint"])
    return info


def version_text(info=None) -> str:
    info = version_info() if info is None else info
    lines = [f"{APP_NAME} {info['app_version']} [{LABEL}]",
             f"fmcwsim {info['fmcwsim_version']} imported from {info['fmcwsim_path']}",
             f"source fingerprint: {info['fingerprint']}",
             f"git revision: {info['git_commit']}{' + uncommitted changes' if info['git_dirty'] else ''}",
             f"frozen: {info['frozen']}; python {info['python']}; numpy {info['numpy']}; scipy {info['scipy']}"]
    if info.get("build_info"):
        m = info["fingerprint_matches_build"]
        lines.append(f"build info: {json.dumps(info['build_info'], sort_keys=True)} -> "
                     f"{'MATCH' if m else ('MISMATCH' if m is False else 'no fingerprint recorded')}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------- selftest
def _canon(a) -> np.ndarray:
    """Canonical float64 array of a plotted quantity: bool / int -> float64; complex -> (real, imag) pairs on a last
    axis; C order. Its bytes are what the selftest hashes."""
    arr = np.asarray(a)
    if np.iscomplexobj(arr):
        arr = np.stack([arr.real, arr.imag], axis=-1)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _num(v):
    """JSON-safe number: finite float as float (repr round-trips exactly), NaN / inf as strings."""
    f = float(v)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    return f


def array_record(a) -> dict:
    """{shape, dtype (as given), sha256 of the canonical float64 bytes, samples at SAMPLE_FRACTIONS of the flattened
    array (index -> value)}."""
    raw = np.asarray(a)
    c = _canon(raw)
    flat = c.reshape(-1)
    n = flat.size
    idx = sorted({int(round(fr * (n - 1))) for fr in SAMPLE_FRACTIONS}) if n else []
    return {"shape": list(c.shape), "dtype": str(raw.dtype), "sha256": hashlib.sha256(c.tobytes()).hexdigest(),
            "samples": {str(i): _num(flat[i]) for i in idx}}


def _value_record(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return _num(v)
    if isinstance(v, (tuple, list)):
        return [_value_record(x) for x in v]
    if hasattr(v, "__dataclass_fields__"):
        return {k: _value_record(getattr(v, k)) for k in v.__dataclass_fields__}
    if isinstance(v, np.ndarray):
        return array_record(v)
    if v is None:
        return None
    return str(v)


def result_record(result) -> dict:
    """Selftest record of one InstrumentResult: every series array (ARRAY_FIELDS) and every value."""
    series = []
    for s in result.series:
        arrays = {f: array_record(getattr(s, f)) for f in ARRAY_FIELDS if getattr(s, f, None) is not None}
        series.append({"name": s.name, "panel": int(s.panel), "style": s.style, "kind": s.kind, "status": s.status,
                       "arrays": arrays})
    return {"title": result.title, "instrument": result.instrument, "label": result.label, "series": series,
            "values": {str(k): _value_record(v) for k, v in result.values.items()}}


def selftest_plan(presets=None, tabs=None, E=None) -> list:
    """The (tab, view, preset) triples of the selftest: every tab, every runnable view of it, every preset that serves
    that view (presets_for), optionally restricted to `presets`; a tab without a runnable view gives one
    (tab, None, None) entry (recorded NOT EVALUATED)."""
    E = adapter() if E is None else E
    all_tabs = tabs_for(E) if tabs is None else tuple(tabs)
    keep = None if presets is None else set(presets)
    plan = []
    for tab in all_tabs:
        views = tab_views(tab, E)
        if not views:
            plan.append((tab, None, None))
            continue
        for v in views:
            for pn in presets_for(v, E):
                if keep is None or pn in keep:
                    plan.append((tab, v, pn))
    return plan


def selftest(presets=None, tabs=None, E=None, progress=None) -> dict:
    """Run every (tab, view, preset) of selftest_plan headless through the adapter with the GUI's default panel
    values (the same mapping as the GUI) and return the JSON-ready report. Unavailable tabs are recorded as NOT
    EVALUATED with the adapter message. One result alive at a time (memory)."""
    E = adapter() if E is None else E
    plan = selftest_plan(presets, tabs, E)
    names = tuple(dict.fromkeys(pn for _, _, pn in plan if pn is not None))
    all_tabs = tuple(dict.fromkeys(t for t, _, _ in plan))
    records, n_ok, n_na, n_bad = [], 0, 0, 0
    for tab, inst, pn in plan:
        if inst is None:
            out = Outcome(tab.key, UNAVAILABLE, None, unavailable_message(tab, E))
        else:
            raw = default_raw_controls(pn, inst, E)
            out = compute(tab, raw, E)
        rec = {"preset": pn, "tab": tab.key, "view": inst, "tab_title": tab.title, "instrument": inst,
               "state": out.state, "elapsed_s": round(out.elapsed_s, 3), "message": out.message}
        if out.request is not None:
            rec["request"] = {"instrument": out.request.instrument, "preset": out.request.preset,
                              "kwargs": {k: _value_record(v) for k, v in out.request.kwargs.items()},
                              "dft_kwargs": dict(out.request.dft_kwargs)}
        if out.state == OK:
            rec["result"] = result_record(out.result)
            n_ok += 1
        elif out.state == UNAVAILABLE:
            rec["evidence"] = NOT_EVALUATED
            n_na += 1
        else:
            n_bad += 1
        records.append(rec)
        if progress is not None:
            progress(rec)
        del out
        gc.collect()
    info = version_info()
    return {"schema": SELFTEST_SCHEMA, "label": LABEL, "app": APP_NAME, "app_version": APP_VERSION,
            "version_info": info, "presets": list(names), "tabs": [t.key for t in all_tabs],
            "n_records": len(records), "n_ok": n_ok, "n_not_available": n_na, "n_failed": n_bad,
            "notice": about_text(E), "records": records}


def write_json(obj, path) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=False, allow_nan=False), encoding="utf-8")


def compare_selftests(a: dict, b: dict) -> list:
    """Differences between two selftest reports (e.g. frozen exe vs .venv Python): records missing on either side,
    state changes, and every array whose sha256 / shape differs, or value that differs. Empty list = identical."""
    diffs = []
    if a.get("schema") != b.get("schema"):
        diffs.append(f"schema {a.get('schema')} != {b.get('schema')}")
    ka = {(r["preset"], r["tab"], r.get("view")): r for r in a.get("records", ())}
    kb = {(r["preset"], r["tab"], r.get("view")): r for r in b.get("records", ())}
    if len(ka) != len(a.get("records", ())) or len(kb) != len(b.get("records", ())):
        diffs.append("duplicate (preset, tab, view) records in a report")
    for k in sorted(set(ka) | set(kb), key=str):
        if k not in ka or k not in kb:
            diffs.append(f"{k}: present in only one report")
            continue
        ra, rb = ka[k], kb[k]
        if ra["state"] != rb["state"]:
            diffs.append(f"{k}: state {ra['state']} != {rb['state']}")
            continue
        if ra["state"] != OK:
            continue
        sa, sb = ra["result"]["series"], rb["result"]["series"]
        if len(sa) != len(sb):
            diffs.append(f"{k}: {len(sa)} series != {len(sb)}")
            continue
        for x, y in zip(sa, sb):
            if x["name"] != y["name"] or set(x["arrays"]) != set(y["arrays"]):
                diffs.append(f"{k}: series {x['name']!r} / {y['name']!r} differ in name or fields")
                continue
            for f in x["arrays"]:
                if (x["arrays"][f]["sha256"] != y["arrays"][f]["sha256"]
                        or x["arrays"][f]["shape"] != y["arrays"][f]["shape"]):
                    diffs.append(f"{k}: series {x['name']!r} field {f}: sha256 / shape differ")
        if ra["result"]["values"] != rb["result"]["values"]:
            diffs.append(f"{k}: values differ")
    return diffs


def signature_text(fn) -> str:
    """Signature of an adapter function (for the generic-tab header); never raises."""
    try:
        return str(inspect.signature(fn))
    except (TypeError, ValueError):
        return "(...)"
