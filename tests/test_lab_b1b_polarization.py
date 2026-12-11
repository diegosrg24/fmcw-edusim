"""B1b (campaign C, AUD-03): ONE presentation per physical parameter for the polarization fields that scope 2 and scope 5 both show.

rx.polarization_model, rx.pol_tx_state and rx.pol_tx_angle_deg are presented by scope 2 (lab_compute_a) and scope 5 (lab_compute_b). Before B1b: toggle buttons / a -180 ... 180 deg slider
in scope 2, a dropdown / a FloatText in scope 5 (two widget objects of one field). Now both scopes build them from the ONE definition lab_compute_a.SHARED_STYLE / SHARED_LABELS.

Oracles (independent of the code under test): the lab_core field registry (unit, legal range, choices); the widget class rule written here (choice + 'toggle_buttons' -> ToggleButtons,
float + 'slider' -> FloatSlider); the real ipywidgets objects lab_ui builds in process (no kernel, no browser); the closed form PLF = cos^2(angle difference) of two linear states
(cos^2 60 deg = 1/4). SYNTHETIC; laboratory values are EXAMPLES."""
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as A  # noqa: E402
from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402

SHARED = ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg")
RX_TWINS = {"rx.pol_rx_state": "rx.pol_tx_state", "rx.pol_rx_angle_deg": "rx.pol_tx_angle_deg"}
# the widget class each field must have in BOTH scopes (written here from the researcher's AUD-03 request: the scope-2 look, kept)
WANT_CLASS = {"rx.polarization_model": "ToggleButtons", "rx.pol_tx_state": "ToggleButtons", "rx.pol_tx_angle_deg": "FloatSlider",
              "rx.pol_rx_state": "ToggleButtons", "rx.pol_rx_angle_deg": "FloatSlider"}


def states(scale):
    """The default scene and the two configurations in which every polarization field is ACTIVE (linear TX and RX; circular TX)."""
    st = L.default_state(scale)
    return (st, L.set_fields(st, {"rx.polarization_model": "states", "rx.pol_tx_state": "linear", "rx.pol_rx_state": "linear"}),
            L.set_fields(st, {"rx.polarization_model": "states", "rx.pol_tx_state": "RHC", "rx.pol_rx_state": "LHC"}))


def scope2_specs(st):
    return {s.path: s for s in A.controls(A.SCOPES[1], st)}


def scope5_specs(st):
    """The scope-5 specs as lab_view_b builds its widgets from them (present_spec)."""
    return {s.path: s for s in map(VB.present_spec, B.controls("B5", st))}


def look(s):
    return (s.kind, s.unit, s.display_unit, s.scale, s.lo, s.hi, bool(s.lo_open), bool(s.hi_open), tuple(s.choices or ()), s.widget, s.slider, s.label)


def built(spec, value):
    """(class name, (min, max) or None, options or None) of the widget lab_ui really builds (closed right away)."""
    w, _ts, _tw, _k = U._make_widget(spec, value)
    try:
        rail = (float(w.min), float(w.max)) if hasattr(w, "min") else None
        return type(w).__name__, rail, tuple(getattr(w, "options", ()) or ()) or None
    finally:
        w.close()


@pytest.mark.parametrize("scale", L.SCALES)
@pytest.mark.parametrize("path", SHARED)
def test_a_shared_polarization_field_has_one_presentation_in_scopes_2_and_5(scale, path):
    reg = L.field_registry(L.default_state(scale))[path]
    for st in states(scale):
        s2, s5 = scope2_specs(st)[path], scope5_specs(st)[path]
        assert look(s2) == look(s5), (st.name, look(s2), look(s5))
        # unit and legal range = the registry's (the oracle); the rail of the angle is the field's WHOLE legal range
        assert (s2.unit, s2.lo, s2.hi, tuple(s2.choices or ())) == (reg.unit, reg.lo, reg.hi, tuple(reg.choices or ()))
        if s2.kind == "float":
            assert (s2.slider[0] * s2.scale, s2.slider[1] * s2.scale) == (reg.lo, reg.hi) and s2.display_unit == "deg" and s2.scale == 1.0
        v = L.get_field(st, path)
        c2, c5 = built(s2, v), built(s5, v)
        assert c2 == c5 and c2[0] == WANT_CLASS[path], (c2, c5)
        if c2[2] is not None:
            assert c2[2] == tuple(reg.choices)                                     # every legal choice is offered, nothing else


@pytest.mark.parametrize("scale", L.SCALES)
@pytest.mark.parametrize("rx_path", sorted(RX_TWINS))
def test_the_receive_state_and_angle_look_like_their_transmit_counterparts(scale, rx_path):
    """Scope 5 only: the receive-side state / angle take the transmit counterpart's presentation (same legal range and choices in the registry, so the same rail is legal)."""
    tx_path = RX_TWINS[rx_path]
    reg = L.field_registry(L.default_state(scale))
    assert (reg[rx_path].unit, reg[rx_path].lo, reg[rx_path].hi, reg[rx_path].choices) == (reg[tx_path].unit, reg[tx_path].lo, reg[tx_path].hi, reg[tx_path].choices)
    for st in states(scale):
        s5 = scope5_specs(st)
        drop = lambda s: look(s)[:-1]                                              # the label differs (RX / TX)
        assert drop(s5[rx_path]) == drop(s5[tx_path])
        assert built(s5[rx_path], L.get_field(st, rx_path))[0] == WANT_CLASS[rx_path]
        assert s5[rx_path].label.startswith("RX ") and s5[tx_path].label.startswith("TX ")


def _world(order, scale="scaled_educational"):
    store = L.LabStore(L.default_state(scale))
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    runner = C.ChainRunner()
    panels = {}
    for grp in order:
        if grp == "A":
            panels.update(VA.make_panels(ctrl, runner, lazy=True, blocks=("B2",)))
        else:
            panels.update(VB.make_panels(ctrl, runner, lazy=True, blocks=("B4", "B5"), include_mode=False))
    ctrl.start()
    ctrl.debouncer.flush()
    return store, ctrl, panels


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")], ids=["scope2-first", "scope5-first"])
def test_scopes_2_and_5_share_one_widget_per_polarization_field_and_stay_in_step(order):
    """Whichever scope builds first, both show the SAME control row (one widget object per field), so they cannot disagree; a write through it reaches the state, a state change
    reaches it, and the effective PLF of the engine follows the closed form."""
    store, ctrl, p = _world(order)
    p2, p5 = p["B2"], p["B5"]
    for path in SHARED:
        assert p2.rows[path] is p5.rows[path] is ctrl.rows[path], path
        assert type(p5.rows[path].widget).__name__ == WANT_CLASS[path]
    # the scalar model hides the state / angle in scope 2 (panel-local slot) while scope 5 keeps the row visible and greyed (lab_view_a._Slot contract, I1)
    assert p2.slots["rx.pol_tx_state"].hidden and p5.rows["rx.pol_tx_state"].box.layout.display != "none" and p5.rows["rx.pol_tx_state"].widget.disabled
    # write through the widget (scope 5 shows it): the store gets it
    p5.rows["rx.polarization_model"].widget.value = "states"
    ctrl.debouncer.flush()
    assert store.state.rx.polarization_model == "states" and not p2.slots["rx.pol_tx_state"].hidden
    p5.rows["rx.pol_tx_state"].widget.value = "linear"
    ctrl.debouncer.flush()
    assert store.state.rx.pol_rx_state == "linear"                                  # default receive state (the closed form below needs two linear states)
    p2.rows["rx.pol_tx_angle_deg"].widget.value = 60.0
    ctrl.debouncer.flush()
    st = store.state
    assert st.rx.pol_tx_angle_deg == 60.0 and p5.rows["rx.pol_tx_angle_deg"].widget.value == 60.0
    # the engine parameter it drives: PLF of two linear states = cos^2(60 deg - rx angle) (closed form); DERIVED tolerance: cos of a rounded radian, squared, <= 8 eps
    want = math.cos(math.radians(60.0 - st.rx.pol_rx_angle_deg)) ** 2
    assert abs(C.effective_plf(st) - want) <= 8 * 2.0 ** -52 and st.rx.pol_rx_angle_deg == 0.0 and abs(want - 0.25) <= 8 * 2.0 ** -52
    # a state change made elsewhere (store) reaches the one widget both scopes show
    store.set("rx.pol_tx_angle_deg", -30.0)
    ctrl.debouncer.flush()
    assert p2.rows["rx.pol_tx_angle_deg"].widget.value == -30.0 and p5.rows["rx.pol_tx_angle_deg"] is p2.rows["rx.pol_tx_angle_deg"]
    store.set("rx.polarization_model", "scalar")
    ctrl.debouncer.flush()
    assert p2.rows["rx.polarization_model"].widget.value == "scalar" and p2.slots["rx.pol_tx_angle_deg"].hidden
    assert all(getattr(x, "errors", []) == [] for x in p.values()) and ctrl.debouncer.errors == []


def test_the_shared_definition_is_one_table():
    """Scope 5 takes the three fields from lab_compute_a's table: changing the ONE definition changes both scopes (no second copy to drift)."""
    assert set(A.SHARED_WITH_SCOPE5) == set(SHARED) and set(SHARED) <= set(A.SHARED_STYLE) and set(SHARED) <= set(A.SHARED_LABELS)
    for path in SHARED:
        assert B._POL_STYLE[path] == dict(A.SHARED_STYLE[path], label=A.SHARED_LABELS[path])
