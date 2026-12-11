"""I1 (campaign C, 2026-11-30), finding C3-RV-01 (MAJOR) and C3-R1 / C3-R3: after the release of the rotated transmit boresight (lab_core.BORESIGHT_ROTATION_RELEASED True) every
scope-2 sentence the student can read is TRUE for the released behaviour; the sentences whose truth depends on the release switch follow it (a rollback - the switch off - states the
named refusal L-BORESIGHT-ROTATION-PENDING); the target angles are stated as RADAR-frame angles. SYNTHETIC; no number is computed here.

ORACLES (independent of the text under test): lab_core's own behaviour for the same configuration (validate: is the rotation refused, by which id), the release constant itself, and
the text actually shown (module constants, the call-time API `get_scope_text` / `plot_text` / `control_effect`, and the REAL in-process ipywidgets tree of the scope-2 panel).
Generic staleness rule (stronger than the C3 phrase list, which is checked too): a sentence that speaks of the boresight / a rotation AND of a refusal or a pending state must state
the switch-off condition explicitly."""
import html
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as TA  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402

C3_STALE = ("REFUSED by name until", "PENDING: a rotated boresight", "This is PENDING", "same PENDING refusal", "until its release (PENDING)", "PENDING: a value other than 0")
OFF_MARKERS = ("switch is off", "switch off", "is OFF in this build", "switched off", "rollback")
PENDING_ID = "L-BORESIGHT-ROTATION-PENDING"
BORESIGHT_PATHS = ("tx.boresight_azimuth_deg", "tx.boresight_elevation_deg")


def plain(t):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t or ""))).strip()


def strings(obj, seen=None):
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict) or hasattr(obj, "values") and not hasattr(obj, "__dataclass_fields__"):
        try:
            return [s for v in obj.values() for s in strings(v, seen)]
        except TypeError:
            return []
    if isinstance(obj, (tuple, list)):
        return [s for v in obj for s in strings(v, seen)]
    if hasattr(obj, "__dataclass_fields__"):
        return [s for k in obj.__dataclass_fields__ for s in strings(getattr(obj, k), seen)]
    return []


def widget_text(w, seen=None):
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
        out += widget_text(ch, seen)
    return out


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", plain(text)) if s.strip()]


def stale_sentences(texts):
    """Sentences that speak of the boresight / a rotation and of a refusal / pending state WITHOUT stating the switch-off condition."""
    bad = []
    for t in texts:
        for s in sentences(t):
            low = s.lower()
            if ("boresight" in low or "rotat" in low) and ("refused" in low or "pending" in low) and not any(m.lower() in low for m in OFF_MARKERS):
                bad.append(s)
    return bad


def scope2_sources():
    """Every text of scope 2 a panel can show (call-time API) plus the view-layer constants of scope 2."""
    t = TA.get_scope_text("scope2_tx")
    effects = [TA.control_effect(p) for p in BORESIGHT_PATHS] + [TA.control_effect(e.path) for e in TA.CONTROL_EFFECTS["scope2_tx"]]
    plots = [TA.plot_text(p.plot_id) for p in t.plots]
    conds = [c.sentence() for c in TA.CONDITIONS["scope2_tx"]]
    return {"scope text": strings(t), "control effects": strings(effects), "plot texts": strings(plots), "condition sentences": conds,
            "CONTROL_GROUPS['B2']": strings(VA.CONTROL_GROUPS["B2"]), "TARGET_GROUP_TITLE['B2']": [VA.TARGET_GROUP_TITLE["B2"]],
            "ESSENTIAL_TITLES['B2']": [VA.ESSENTIAL_TITLES["B2"]]}


def rotated_state():
    return L.set_fields(L.default_state("lab_class_example"), {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 25.0, "tx.boresight_elevation_deg": 6.0,
                                                               "targets[t1].azimuth_deg": 18.0, "targets[t1].elevation_deg": 4.0})


def b2_panel(st):
    store = L.LabStore(st)
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    panels = VA.make_panels(ctrl, C.ChainRunner(), lazy=True, blocks=("B2",))
    ctrl.start()
    ctrl.debouncer.flush()
    return panels["B2"], ctrl


# ============================================================================================ released (the product)
def test_the_release_is_the_product_and_lab_core_evaluates_a_rotated_boresight():
    """The premise, from lab_core itself: the switch is on and a rotated boresight raises no boresight finding; B2 runs."""
    assert L.BORESIGHT_ROTATION_RELEASED is True
    rep = L.validate(rotated_state())
    assert not [i for i in rep.ids() if i.startswith("L-BORESIGHT")] and rep.blocks["B2"].runnable


def test_released_scope2_texts_state_no_pending_refusal():
    for name, texts in scope2_sources().items():
        joined = " ".join(texts)
        assert not [p for p in C3_STALE if p in joined], name
        assert stale_sentences(texts) == [], (name, stale_sentences(texts))


def test_released_orientation_sentences_describe_the_evaluated_rotation():
    t = TA.get_scope_text("scope2_tx")
    orient = [s for s in t.interpretation if plain(s).startswith("Orientation")]
    assert len(orient) == 1
    o = plain(orient[0])
    assert "follow the rotated antenna" in o and "radar-frame angles" in o and PENDING_ID not in o and "REFUSED" not in o
    lim = [plain(s) for s in t.limitations if "boresight orientation" in plain(s)]
    assert len(lim) == 1 and "roll is fixed at 0" in lim[0] and "REFUSED" not in lim[0]
    for p in BORESIGHT_PATHS:
        e = TA.control_effect(p)
        assert PENDING_ID not in e.here + e.downstream and "REFUSED" not in e.here + e.downstream and "once released" not in e.downstream, p
    cond = {c.key: c for c in TA.evaluate_validity("scope2_tx", rotated_state())}["boresight_release"]
    assert cond.status == "SATISFIED"


def test_released_scope2_widget_tree_shows_no_pending_refusal_and_states_radar_frame_angles():
    """What the student actually reads: the real scope-2 panel with a rotated boresight (released: no refusal)."""
    p, ctrl = b2_panel(rotated_state())
    texts = widget_text(p.widget)
    joined = plain(" ".join(texts))
    assert "boresight" in joined.lower()
    assert not [s for s in C3_STALE if s in joined] and stale_sentences(texts) == []
    # C3-R1 / C3-R3: the target direction group says RADAR frame; it never claims, unqualified, that the angles are relative to the antenna boresight
    heads = [plain(t) for t in texts if "Direction of target t1" in plain(t)]
    assert heads and all("RADAR frame" in h and "only while the boresight is 0 / 0" in h for h in heads)
    assert "relative to the antenna boresight (azimuth" not in joined
    # the angle shown IS the radar-frame field (oracle: the LabState), while the pattern factor uses the antenna-frame direction (lab_chain.placed_antenna, independent call)
    st = ctrl.state
    row = p.rows["targets[t1].azimuth_deg"]
    assert row.widget.value == pytest.approx(row.to_widget(st.targets.by_id("t1").azimuth_deg), rel=1e-12)
    f_rot = float(C.placed_antenna(st, "tx").pattern_factor(_unit(st)))
    f_unrot = float(C.placed_antenna(L.set_fields(st, {"tx.boresight_azimuth_deg": 0.0, "tx.boresight_elevation_deg": 0.0}), "tx").pattern_factor(_unit(st)))
    assert abs(f_rot - f_unrot) > 1e-3 * max(f_rot, f_unrot)                     # not vacuous: with this boresight the radar-frame angle is NOT the angle relative to the boresight
    assert p.errors == [] and ctrl.debouncer.errors == []


def _unit(st):
    """Direction cosines of target t1 in the radar frame (x along the unrotated boresight), from its azimuth / elevation fields."""
    import math
    import numpy as np
    t = st.targets.by_id("t1")
    az, el = math.radians(t.azimuth_deg), math.radians(t.elevation_deg)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


# ============================================================================================ the switch off (a rollback): the named refusal is stated, and it is what lab_core does
@pytest.fixture
def switched_off(monkeypatch):
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", False)
    yield


def test_switch_off_lab_core_refuses_by_name(switched_off):
    rep = L.validate(rotated_state())
    assert PENDING_ID in {f.id for f in rep.blocks["B2"].findings} and not rep.blocks["B2"].runnable


def test_switch_off_texts_state_the_named_refusal(switched_off):
    t = TA.get_scope_text("scope2_tx")
    o = [plain(s) for s in t.interpretation if plain(s).startswith("Orientation")]
    assert len(o) == 1 and PENDING_ID in o[0] and "REFUSED by name" in o[0] and "rollback" in o[0]
    lim = [plain(s) for s in t.limitations if PENDING_ID in plain(s)]
    assert len(lim) == 1 and "REFUSED by name" in lim[0]
    for p in BORESIGHT_PATHS:
        e = TA.control_effect(p)
        assert PENDING_ID in e.here and "REFUSED by name" in e.here and e.path == p, p
    cond = {c.key: c for c in TA.evaluate_validity("scope2_tx", rotated_state())}["boresight_release"]
    assert cond.status == "NOT_SATISFIED" and PENDING_ID in cond.reason
    assert TA.plot_text("b2.pattern") is TA.get_scope_text("scope2_tx").plot("b2.pattern")
    assert TA.validate_all() == []
    # and every refusal sentence of the rollback states its condition (the generic rule holds in both states)
    for name, texts in scope2_sources().items():
        assert stale_sentences(texts) == [], (name, stale_sentences(texts))


def test_switch_off_scope2_widget_tree_states_the_refusal(switched_off):
    p, _ctrl = b2_panel(L.set_fields(L.default_state("lab_class_example"), {"tx.pattern": "rectangular_aperture"}))
    joined = plain(" ".join(widget_text(p.widget)))
    assert PENDING_ID in joined and "REFUSED by name" in joined


def test_the_switch_value_selects_the_text_at_call_time(monkeypatch):
    on = TA.get_scope_text("scope2_tx")
    assert on is TA.SCOPE_2 and TA.control_effect("tx.boresight_azimuth_deg") in TA.CONTROL_EFFECTS["scope2_tx"]
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", False)
    off = TA.get_scope_text("scope2_tx")
    assert off is not on and off.plots == on.plots and off.equations == on.equations
    assert [a for a, b in zip(on.interpretation, off.interpretation) if a != b] and len(on.interpretation) == len(off.interpretation)
    assert TA.get_scope_text("scope1_generation") is TA.SCOPE_1 and TA.get_scope_text("scope3_propagation") is TA.SCOPE_3
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", True)
    assert TA.get_scope_text("scope2_tx") is on


def test_the_c3_phrase_guard_still_discriminates():
    """The conditional b2.pattern artifact keeps the phrase the C3 guard looks for (`tests/test_lab_c3_texts.py`), and the 'boresight_release' texts carry no C3 stale phrase."""
    plots = " ".join(strings(TA._S2_PLOTS))
    assert "while its release is pending" in plots and not [p for p in C3_STALE if p in plots]
