"""C3 fix pass 1, finding C3-RV-01 (MAJOR, independent review 2026-11-30): after the release of the rotated boresight (lab_core.BORESIGHT_ROTATION_RELEASED True)
the scope-2 panel must not tell the student that a rotated boresight is REFUSED / PENDING, because the same panel shows an EVALUATED rotated result and the validity row
'boresight_release' SATISFIED. SYNTHETIC; no number is computed here.

ORACLE: the released constant itself (lab_core) and the text actually shown, read (a) from the module constants that feed the scope-2 panel (lab_text_a, lab_view_a) and
(b) from the REAL in-process ipywidgets tree of the scope-2 panel (lab_view_a.make_panels on a lab_ui.LabController, manual debouncer; no browser, no kernel).
The stale phrases are the five the reviewer found (build_lab/C3/verify/rv_func_widgets.py, section 3) plus the ControlEffect clause 'PENDING: a value other than 0'.
Conditional sentences that stay TRUE after the release ('while its release is pending', 'while the release switch is off', the 'boresight_release' FAILURE text) are NOT flagged.

STATUS: CLOSED by I1 (lab_text_a / lab_view_a corrected; build_lab/I1/IMPLEMENTATION_NOTES.md, section 1). Until then both tests carried xfail(strict=True) markers (the sentences
lived in files C3 did not own); they XPASSed once I1 corrected the text, and B1c removed the markers (build_lab/B1c/IMPLEMENTATION_NOTES.md), so the two tests now assert the corrected
behaviour and fail if a stale pending-refusal sentence returns. No tolerance; no assertion was changed."""
import html
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as TA  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402

STALE = ("REFUSED by name until", "PENDING: a rotated boresight", "This is PENDING", "same PENDING refusal", "until its release (PENDING)",
         "PENDING: a value other than 0")


def _plain(t):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t or ""))).strip()


def _strings(obj, seen=None):
    """Every str reachable in a (nested) dataclass / tuple / list / dict value."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _strings(v, seen)]
    if isinstance(obj, (tuple, list)):
        return [s for v in obj for s in _strings(v, seen)]
    if hasattr(obj, "__dataclass_fields__"):
        return [s for k in obj.__dataclass_fields__ for s in _strings(getattr(obj, k), seen)]
    return []


def _widget_text(w, seen=None):
    seen = set() if seen is None else seen
    if id(w) in seen:
        return []
    seen.add(id(w))
    out = [v for v in (getattr(w, a, None) for a in ("value", "description", "tooltip", "placeholder")) if isinstance(v, str)]
    for a in ("titles", "_titles"):
        v = getattr(w, a, None)
        if isinstance(v, (tuple, list)):
            out += [x for x in v if isinstance(x, str)]
        elif isinstance(v, dict):
            out += [x for x in v.values() if isinstance(x, str)]
    for ch in getattr(w, "children", ()) or ():
        out += _widget_text(ch, seen)
    return out


def _hits(text):
    return {p: text.count(p) for p in STALE if p in text}


def test_the_stale_phrase_list_does_not_flag_the_conditional_sentences_that_stay_true():
    """Discrimination guard: the phrase list must not match the sentences that are still true after the release, so the two tests below fail ONLY for the stale
    statements. The 'boresight_release' failure text and the b2.pattern artifact are conditional on the switch being off."""
    cond = [c for c in TA._S2_CONDITIONS if "boresight_release" in " ".join(_strings(c))]
    assert cond, "the scope-2 'boresight_release' condition exists"
    assert not _hits(" ".join(_strings(cond)))
    plots = " ".join(_strings(TA._S2_PLOTS))
    assert "while its release is pending" in plots and not _hits(plots)


def test_released_boresight_scope2_text_sources_state_no_pending_refusal():
    assert L.BORESIGHT_ROTATION_RELEASED is True
    effects = [e for e in TA._S2_EFFECTS if "boresight" in " ".join(_strings(e))]
    assert len(effects) >= 2                                                    # tx.boresight_azimuth_deg / _elevation_deg are documented
    groups = [g for g in VA.CONTROL_GROUPS["B2"] if any("boresight" in s for s in _strings(g))]
    assert groups
    sources = {"_S2_INTERPRETATION": TA._S2_INTERPRETATION, "_S2_LIMITATIONS": TA._S2_LIMITATIONS, "_S2_EFFECTS[boresight]": effects,
               "CONTROL_GROUPS['B2'][boresight]": groups}
    stale = {name: _hits(" ".join(_strings(obj))) for name, obj in sources.items()}
    assert not any(stale.values()), f"stale pending-refusal statements while released: {stale}"


def test_released_boresight_scope2_widget_tree_shows_no_pending_refusal():
    """The text the student actually sees: the real scope-2 panel (lab_view_a) built on one controller, as the notebook composes it, with the rotated boresight set in the
    state (released: no refusal finding)."""
    from fmcwsim import lab_chain as C
    from fmcwsim import lab_ui as U
    assert L.BORESIGHT_ROTATION_RELEASED is True
    st = L.set_fields(L.default_state("lab_class_example"), {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 25.0,
                                                             "tx.boresight_elevation_deg": 6.0, "targets[t1].azimuth_deg": 18.0,
                                                             "targets[t1].elevation_deg": 4.0})
    assert not any(i.startswith("L-BORESIGHT") for i in L.validate(st).ids())    # the release is real for this configuration
    store = L.LabStore(st)
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    panels = VA.make_panels(ctrl, C.ChainRunner(), lazy=True, blocks=("B2",))
    ctrl.start()
    ctrl.debouncer.flush()
    text = _plain(" ".join(_widget_text(panels["B2"].widget)))
    assert "boresight" in text.lower()                                           # the panel renders the orientation controls / texts at all
    assert not _hits(text), f"scope-2 widget tree states a pending refusal while released: {_hits(text)}"
