"""C2b (campaign C, 2026-11-30) - scope 4: SCALE-AWARE slider rails of the target editor (fmcwsim/lab_compute_b.py S4_RAILS / s4_rail / controls('B4')). SYNTHETIC.

Every value of every preset of a scale (lab_core.preset_names(), the reference presets and the default scenes) must lie INSIDE the rail the compute layer declares for that scale, so the lab_ui
widening fallback ('the range widens, never clamps') is never what makes a preset editable. The widget built by lab_ui from the presented spec (lab_view_b.present_spec: read-only use) is checked
to carry exactly the declared rail (no widening happened). Oracles: the preset values themselves (lab_core), closed forms (lambda_min = c / f_max, beta = 4 pi x / lambda_min) and lab_core.option_status.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_b as V  # noqa: E402  (read-only: the presentation the target editor applies)

EPS = float(np.finfo(float).eps)
SCALE_FIELDS = ("range_m", "velocity_mps", "osc_amplitude_m", "osc_frequency_hz")
ALL_PRESETS = tuple(sorted(set(L.preset_names()) | set(L.reference_preset_names())))


def _states():
    out = [(f"default {sc}", L.default_state(sc)) for sc in L.SCALES]
    out += [(n, L.preset_state(n)) for n in ALL_PRESETS]
    return out


def _slider_specs(st):
    """{path: presented ControlSpec} of the scope-4 controls that carry a slider rail (what lab_view_b.TargetEditor builds)."""
    return {s.path: s for s in map(V.present_spec, B.controls("B4", st)) if s.slider}


def test_the_rails_depend_on_the_scale_and_only_the_four_scale_fields_differ():
    lab, sca = (B.controls("B4", L.default_state(sc)) for sc in L.SCALES)
    rl = {s.path.rsplit(".", 1)[1]: s.slider for s in lab}
    rs = {s.path.rsplit(".", 1)[1]: s.slider for s in sca}
    assert set(rl) == set(rs) == set(B._TARGET_FIELDS)
    diff = {f for f in rl if rl[f] != rs[f]}
    assert diff == {"osc_amplitude_m", "osc_frequency_hz"}                      # range and velocity rails coincide by derivation (IMPLEMENTATION_NOTES section 2)
    # hand-written expectations (display units mm and Hz): the lab-class rails are the pre-C2b ones; the scaled ones are new
    assert rl["osc_amplitude_m"] == (0.0, 20.0, 0.1) and rl["osc_frequency_hz"] == (0.0, 5.0, 0.01)
    assert rs["osc_amplitude_m"] == (0.0, 40.0, 0.2) and rs["osc_frequency_hz"] == (0.0, 10.0, 0.01)
    assert rl["range_m"] == rs["range_m"] == (0.0, 10.0, 0.01) and rl["velocity_mps"] == rs["velocity_mps"] == (-5.0, 5.0, 0.01)
    for sc in L.SCALES:
        for f in B._TARGET_FIELDS:
            want = {"lab_class_example": rl, "scaled_educational": rs}[sc][f]
            assert B.s4_rail(f, sc) == want, (sc, f)
    with pytest.raises(L.LabRefusal) as e:
        B.s4_rail("range_m", "nowhere")
    assert e.value.parameter == "scale"


def test_the_audit_gap_the_old_fixed_amplitude_rail_could_not_hold_the_scaled_default():
    """The gap of the audit, restated against the data: the scaled default amplitude 30 mm is outside the pre-C2b fixed 0 ... 20 mm rail (it was reached only by the widening fallback)."""
    x_mm = L.default_state("scaled_educational").targets.targets[0].osc_amplitude_m * 1e3
    assert x_mm == pytest.approx(30.0, rel=4 * EPS) and x_mm > 20.0
    lo, hi, _ = B.s4_rail("osc_amplitude_m", "scaled_educational")
    assert lo <= x_mm <= hi


@pytest.mark.parametrize("name,st", _states(), ids=[n for n, _ in _states()])
def test_every_preset_value_lies_inside_its_scale_rail_without_the_widening_fallback(name, st):
    specs = _slider_specs(st)
    assert specs, name
    for path, s in specs.items():
        v = L.get_field(st, path)
        lo, hi, step = s.slider
        assert lo < hi and step > 0.0
        w = v / s.scale                                                                       # display value (state = widget * scale)
        # DERIVED: one division rounding (<= 1 ulp) of the display conversion; the presets are far from the rail ends except at exact ends (0)
        assert lo - 4 * EPS * abs(w) <= w <= hi + 4 * EPS * abs(w), (name, path, w, s.slider)
        if path.rsplit(".", 1)[1] in SCALE_FIELDS:
            assert s.slider == B.s4_rail(path.rsplit(".", 1)[1], st.scale), (name, path)


@pytest.mark.parametrize("scale", L.SCALES)
def test_the_widget_lab_ui_builds_carries_the_declared_rail_unwidened(scale):
    """The widget of every preset of the scale (lab_ui._make_widget of the presented spec, i.e. what the target editor shows) has min / max EQUAL to the declared rail: nothing was widened."""
    for name, st in _states():
        if st.scale != scale:
            continue
        for path, s in _slider_specs(st).items():
            w, _to_state, to_widget, kind = U._make_widget(s, L.get_field(st, path))
            assert kind == "slider"
            assert (w.min, w.max) == (s.slider[0], s.slider[1]), (name, path, w.min, w.max, w.value)
            assert w.min <= w.value <= w.max


def test_a_scale_change_in_the_target_editor_rebuilds_the_rows_with_the_new_scales_rails():
    """The real widget path (lab_view_b.TargetEditor on a LabController, in process; read-only use of R02's files): the lab-class rows carry the 0 ... 20 mm rail; replacing the configuration by
    the scaled default (what the scale control does) rebuilds the rows with the 0 ... 40 mm rail and the 30 mm value INSIDE it (no widening)."""
    import test_lab_view_b_common as BW
    w = BW.World("lab_class_example", blocks=("B4",), start=False)
    row = w.ctrl.rows["targets[t1].osc_amplitude_m"]
    assert (row.widget.min, row.widget.max) == (0.0, 20.0) and row.widget.value == pytest.approx(3.0)
    w.store.replace(L.default_state("scaled_educational"))
    row = w.ctrl.rows["targets[t1].osc_amplitude_m"]
    assert (row.widget.min, row.widget.max) == (0.0, 40.0) and row.widget.value == pytest.approx(30.0) and row.widget.step == 0.2
    fr = w.ctrl.rows["targets[t1].osc_frequency_hz"]
    assert (fr.widget.min, fr.widget.max) == (0.0, 10.0) and fr.widget.value == 2.0
    w.store.replace(L.default_state("lab_class_example"))
    assert (w.ctrl.rows["targets[t1].osc_amplitude_m"].widget.max, w.ctrl.rows["targets[t1].osc_frequency_hz"].widget.max) == (20.0, 5.0)


@pytest.mark.parametrize("scale", L.SCALES)
def test_the_researchers_0p2_hz_case_is_reachable_with_a_sensible_step(scale):
    lo, hi, step = B.s4_rail("osc_frequency_hz", scale)
    k = round((0.2 - lo) / step)
    # DERIVED: lo + k step is one multiplication (and an exact addition of lo = 0): |error| <= 1 ulp of 0.2
    assert abs(lo + k * step - 0.2) <= 2 * EPS * 0.2, (scale, k, step)
    assert step <= 0.2 / 10.0 and lo < 0.2 < hi                                               # at least ten steps below the 0.2 Hz case
    if scale == "scaled_educational":                                                         # the scaled example 2 Hz too
        k2 = round((2.0 - lo) / step)
        assert abs(lo + k2 * step - 2.0) <= 2 * EPS * 2.0


@pytest.mark.parametrize("scale", L.SCALES)
def test_the_rail_ends_are_legal_and_the_amplitude_rails_span_a_comparable_phase_excursion(scale):
    st = L.default_state(scale)
    g = st.generator
    lam_min = st.propagation.c_mps / (g.f0_hz + g.bandwidth_hz)                                 # closed form: the shortest wavelength of the sweep
    x_max = B.s4_rail("osc_amplitude_m", scale)[1] * 1e-3
    beta = 4.0 * math.pi * x_max / lam_min
    want = {"lab_class_example": 2.22, "scaled_educational": 2.51}[scale]                       # hand-written (IMPLEMENTATION_NOTES section 2): 4 pi 20 mm / 113.1 mm and 4 pi 40 mm / 200 mm
    assert beta == pytest.approx(want, abs=0.01)
    assert math.pi / 2.0 < beta < math.pi                                                      # the same order of excursion in both scales
    t1 = st.targets.targets[0].id
    for f in SCALE_FIELDS:
        lo, hi, _ = B.s4_rail(f, scale)
        s = {s.path: s for s in map(V.present_spec, B.controls("B4", st))}[f"targets[{t1}].{f}"]
        assert L.option_status(st, f"targets[{t1}].{f}", hi * s.scale)[0] != "REFUSED", (scale, f, hi)
        lo_status = L.option_status(st, f"targets[{t1}].{f}", lo * s.scale)[0]
        # the left ends of range (R >= x_r) and frequency (f_m > 0) are CONDITIONALLY refused, exactly as before C2b (lab_app.repair_rail moves them to the first legal step)
        assert (lo_status == "REFUSED") is (f in ("range_m", "osc_frequency_hz")), (scale, f, lo_status)
