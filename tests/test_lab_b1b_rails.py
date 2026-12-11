"""B1b (campaign C, AUD-01 / AUD-02): every preset value of every slider lies on the slider's DECLARED rail; the lab_ui widening fallback ('the rail widens, never clamps') is a safety
net for typed values, never the way a preset is shown.

* Scopes 1-6 (AUD-01): for the default scene and EVERY preset of each scale, every float slider the views build (scopes 1-3: lab_compute_a.controls + the scope-4 presentation of the
  target mirrors + lab_view_a.UNIT_OVERRIDES; scopes 4-6: lab_view_b.present_spec(lab_compute_b.controls)) holds the state's value, ACTIVE OR INACTIVE (an inactive value is shown
  as soon as its 'when' condition is met, e.g. the TX aperture when a pattern is chosen), and the REAL widget lab_ui._make_widget builds for it has exactly the declared rail as its
  min / max (no widening happened). The TX aperture rail is 1 ... 12 wavelengths of the scene (VAL2 ui-VALF-05, unchanged); B1a made the scaled DEFAULT aperture valid (2 m) and B2p
  gave the 27 scaled PRESETS the same rule (B1b-OPEN-1 CLOSED: no state is excluded any more; B2t removed the exclusion and the strict xfail, see build_lab/B2t).
* Scope 8 (AUD-02): the V_ref slider twin rail (lab_view_c.S8_SLIDERS) holds every V_ref of every preset and of the two synthetic one-click examples (1.1 V, 5 V), and the real
  SliderTwin built on the extreme presets has the declared log rail (no widening).
* The cross-preset case (a panel built for the scale's default scene, then a preset of the same scale loaded: the widget is REUSED) is pinned to its documented open cases.

Oracles: the lab_core values of the presets (lab_core.preset_state), the registry legal range, the ipywidgets objects (min / max), the hand-written ADC example table. Tolerance: 4 eps
relative (DERIVED: one division by the display scale (<= 1 ulp) and the rail ends' own rounding, as AUDIT). SYNTHETIC; laboratory values are EXAMPLES."""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import lab_compute_a as A  # noqa: E402
from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402
from fmcwsim import lab_view_c as VC  # noqa: E402

EPS = np.finfo(float).eps
SCOPES16 = tuple(A.SCOPES) + ("B4", "B5", "B6")


def scale_states(scale):
    return (L.default_state(scale),) + tuple(L.preset_state(n) for n in L.preset_names() if L.preset_state(n).scale == scale)


STATES = [pytest.param(scale, i, id=f"{scale}-{st.name}") for scale in L.SCALES for i, st in enumerate(scale_states(scale))]


def presented(scope, st):
    """The ControlSpecs a scope-1 ... 6 panel builds its widgets from (the views' presentation, read from their public constants / functions)."""
    if scope in A.SCOPES:
        out = []
        for s in A.controls(scope, st):
            if s.path.startswith("targets["):
                s = dataclasses.replace(VB.present_spec(s), label=s.label)
            if s.path in VA.UNIT_OVERRIDES and s.kind == "float":
                s = dataclasses.replace(s, display_unit=VA.UNIT_OVERRIDES[s.path], scale=1.0)
            out.append(s)
        return out
    return [VB.present_spec(s) for s in B.controls(scope, st)]


def inside(v, lo, hi):
    tol = 4.0 * EPS * max(abs(v), abs(lo), abs(hi), 1.0)
    return lo - tol <= v <= hi + tol


# B1b-OPEN-1 CLOSED (B2p, 2026-11-30): B1a gave the DEFAULT scaled scene a valid inactive TX aperture (2 m = 2 wavelengths); the 27 scaled PRESETS (24 ref_*_scaled_* + 3 edusim) kept
# the inactive 0.22 m (< 1 wavelength = 1 m) and were excluded here by an exact predicate (`known_open`) and pinned by a strict xfail. B2p applied lab_core.scaled_aperture_defaults_m('tx')
# to the inactive TX aperture of every scaled preset (an inactive field: no hash, no engine object, no result changes). B2t removed the exclusion (every state is checked below) and
# replaced the strict xfail by the positive assertion of the closed behaviour.
SCALED_DEFAULT_NAME = L.default_state("scaled_educational").name
# K1 (researcher decision G-02, 2026-12-01): B1b-OPEN-1 is RE-OPENED as a documented consequence of the decision. The scaled TX default is the historical 0.22 m again (lab_core.
# SCALED_APERTURE_SIDES == ()), below one scaled wavelength, so on EVERY scaled state (default + 27 presets) the three INACTIVE scope-2 TX aperture sliders show 0.22 m below their
# declared rail (1 ... 12 wavelengths, unchanged) and the real widget widens its minimum (never clamps). They are excluded by an EXACT predicate (`k1_known_open`: scope 2, a TX
# aperture path, scaled, value 0.22 m, INACTIVE, off-rail AND widened) and pinned positively by test_k1_b1b_open_1_reopened_...; anything else off the rail still fails.
K1_TX_APERTURE_VALUE = 0.22


def k1_known_open(st, case):
    sc, s, v, off, wid = case
    return (st.scale == "scaled_educational" and sc == A.SCOPES[1] and s.path in A.TX_APERTURE_PATHS and v == K1_TX_APERTURE_VALUE and off and wid
            and not U._is_active(st, s.path)[0])


def slider_cases(st):
    """[(scope, spec, value, off_rail, widened)] of every float slider of scopes 1-6 for the state; `widened`: the REAL widget's min / max differ from the declared rail."""
    out = []
    for scope in SCOPES16:
        for s in presented(scope, st):
            if s.kind != "float" or s.widget not in ("slider", "logslider"):
                continue
            v = L.get_field(st, s.path)
            if v is None:
                continue
            w, _ts, _tw, _k = U._make_widget(s, v)
            try:
                off = wid = False
                if s.slider is not None:                           # a DECLARED rail: the value must be on it and the widget must not have widened it
                    lo, hi = float(s.slider[0]), float(s.slider[1])
                    off = not inside(float(v) / s.scale, lo, hi)
                    wlo, whi = (10.0 ** w.min, 10.0 ** w.max) if s.widget == "logslider" else (w.min, w.max)
                    wid = not (math.isclose(wlo, lo, rel_tol=1e-12) and math.isclose(whi, hi, rel_tol=1e-12))
                out.append((scope, s, v, off, wid))
            finally:
                w.close()
    return out


@pytest.mark.parametrize("scale,i", STATES)
def test_every_preset_value_of_every_slider_of_scopes_1_to_6_is_on_its_declared_rail(scale, i):
    st = scale_states(scale)[i]
    cases = slider_cases(st)
    assert len(cases) >= 20, len(cases)                                    # not vacuous: the sliders of scopes 1-6 were seen
    assert sum(1 for c in cases if c[1].slider is not None) >= 15
    bad = [(sc, s.path, float(v) / s.scale, s.display_unit, s.slider[:2], "active" if U._is_active(st, s.path)[0] else "inactive", off, wid)
           for sc, s, v, off, wid in cases if (off or wid) and not k1_known_open(st, (sc, s, v, off, wid))]
    assert not bad, bad
    assert sum(1 for c in cases if k1_known_open(st, c)) == (3 if scale == "scaled_educational" else 0)     # K1: exactly the three documented TX apertures, scaled only


def test_k1_b1b_open_1_reopened_every_scaled_state_shows_the_historical_tx_aperture_below_the_rail():
    """B1b-OPEN-1 (closed by B2p, RE-OPENED by K1 / G-02): each of the 28 scaled states (default + 27 presets) holds the INACTIVE historical TX aperture 0.22 m (B2p: the rule's 2 m);
    the scope-2 slider's declared rail stays 1 ... 12 wavelengths, the value lies below it and the REAL widget widened its minimum to show it (84 cases: 28 states x 3 sizes, all
    inspected: not vacuous). A pattern chosen there is refused by name (L-PATTERN-APERTURE)."""
    states = scale_states("scaled_educational")
    assert len(states) == 28 and states[0].name == SCALED_DEFAULT_NAME and L.SCALED_APERTURE_SIDES == ()
    seen = []
    for st in states:
        for case in slider_cases(st):
            sc, s, v, off, wid = case
            if s.path in A.TX_APERTURE_PATHS:
                assert v == K1_TX_APERTURE_VALUE and not U._is_active(st, s.path)[0], (st.name, s.path, v)
                assert off and wid and k1_known_open(st, case), (st.name, s.path, v, s.slider)
                seen.append((st.name, s.path))
    assert len(seen) == len(set(seen)) == 28 * 3, len(seen)


def test_the_tx_aperture_rail_is_one_to_twelve_wavelengths_and_every_preset_aperture_is_a_legal_one():
    """The rail of the aperture is derived from the scene wavelength (lab_chain.pattern_wavelength_m = c / f_min), independent of the value; every preset aperture (active or not) lies
    on it, so selecting a pattern never REFUSES the preset aperture (antenna_pattern.MIN_APERTURE_WAVELENGTHS = 1). No exception since B1b-OPEN-1 closed (B2p).
    K1 (G-02): on the LAB-CLASS states this holds unchanged; on the 28 SCALED states the aperture is the historical 0.22 m, below one wavelength, so selecting a pattern there IS
    refused by name (L-PATTERN-APERTURE) - the documented consequence of the decision (B1b-OPEN-1 re-opened). The rail ends are unchanged on every state."""
    from fmcwsim import antenna_pattern as AP
    from fmcwsim import lab_chain as C
    n_checked = 0
    for scale in L.SCALES:
        for st in scale_states(scale):
            lam = float(C.pattern_wavelength_m(st))
            specs = {s.path: s for s in A.controls(A.SCOPES[1], st)}
            for p in A.TX_APERTURE_PATHS:
                s = specs[p]
                assert s.slider[0] * s.scale == pytest.approx(lam * (1.0 + 1e-6), rel=4 * EPS) and s.slider[1] * s.scale == pytest.approx(12.0 * lam, rel=4 * EPS)
                v = L.get_field(st, p)
                n_checked += 1
                if scale == "scaled_educational":
                    assert v == K1_TX_APERTURE_VALUE < AP.MIN_APERTURE_WAVELENGTHS * lam, (st.name, p, v, lam)
                else:
                    assert v >= AP.MIN_APERTURE_WAVELENGTHS * lam, (st.name, p, v, lam)
    assert n_checked == 3 * sum(len(scale_states(sc)) for sc in L.SCALES) == 3 * 58         # B2t: every state is checked (B1b-OPEN-1 closed by B2p)


# ============================================================================================================ scope 8: V_ref (AUD-02)
ADC_EXAMPLE_VREF = {"10 bit, 5 V reference, unipolar": 5.0, "10 bit, 1.1 V reference, unipolar": 1.1}          # the researcher's synthetic examples, written here


def test_the_vref_rail_holds_every_preset_and_both_one_click_examples():
    kind, (lo, hi) = VC.S8_SLIDERS["adc.v_ref_v"]
    assert kind == "log" and 0.0 < lo < hi
    reg = L.field_registry(L.default_state())["adc.v_ref_v"]
    assert reg.lo <= lo and hi <= reg.hi                                   # the rail is inside the legal range (every slider position is a legal V_ref)
    assert {k: v["v_ref_v"] for k, v in K.ADC_EXAMPLES.items()} == ADC_EXAMPLE_VREF
    vals = {(st.name, st.adc.v_ref_v) for sc in L.SCALES for st in scale_states(sc)} | {(k, v) for k, v in ADC_EXAMPLE_VREF.items()}
    off = sorted(x for x in vals if not inside(x[1], lo, hi))
    assert not off, off
    vmin, vmax = min(v for _n, v in vals), max(v for _n, v in vals)
    assert vmin == 0.0125 and vmax == 5.0                                  # the extremes the rail was derived from (CW lab-class reference presets; the 5 V example)
    # the derivation stated in lab_view_c: the decade below the smallest value, the decade above the largest
    assert (lo, hi) == (10.0 ** math.floor(math.log10(vmin)), 10.0 ** math.ceil(math.log10(vmax)))


@pytest.mark.parametrize("name", ["ref_cw_iq_single_lab_if", "ref_cw_iq_multi_lab_if"])
def test_the_real_vref_slider_twin_holds_the_smallest_presets_without_widening(name):
    """The real scope-8 panel on the CW lab-class reference presets (V_ref 12.5 mV / 25 mV): the SliderTwin's log rail is exactly the declared one and shows the preset value."""
    st = L.preset_state(name)
    assert st.adc.enabled and st.adc.v_ref_v < 0.1                       # the case of the finding (the old rail started at 0.1 V)
    lab = VC.ScopeLab("S8", state=st, backend="manual")                    # built, not started: the panel and its twins exist, nothing is computed
    tw = lab.panel.sliders["adc.v_ref_v"]
    _k, (lo, hi) = VC.S8_SLIDERS["adc.v_ref_v"]
    assert (tw.widget.min, tw.widget.max) == (math.log10(lo), math.log10(hi))
    assert tw.widget.value == pytest.approx(st.adc.v_ref_v, rel=4 * EPS) and tw.widget.value == lab.panel.control_rows["adc.v_ref_v"].widget.value


# ============================================================================================================ cross-preset: a widget built for the default scene, a preset loaded
# A panel keeps a slider whose spec did not change when a preset of the SAME scale is loaded (lab_view_a / lab_view_b reuse rows with an unchanged signature), so its rail is the one
# built for the earlier state. The cases in which a preset value then needs the widening fallback are DOCUMENTED (build_lab/B1b IMPLEMENTATION_NOTES, B1b-N1 / B1b-N2); this test
# fails on any NEW case.
DOCUMENTED_CROSS_PRESET = {
    ("scaled_educational", "tx.a_in_v"),               # B1b-N1 (MINOR, DECISIONS_PENDING): default-centred rail 2.5 ... 40 mV; the presets hold 1 mV (SFCW references) and 300 mV (edusim)
    ("scaled_educational", "generator.bandwidth_hz"),  # B1b-N2 (NOTE): the scaled SFCW references keep an INACTIVE leftover B = 505 MHz (hidden for SFCW)
    # B2t: the three tx.pattern_*_m entries of B1b-OPEN-1 were removed (closed by B2p: the scaled presets hold the default's 2 m), so a new aperture case now FAILS this test
    # K1 (G-02, 2026-12-01): B1b-OPEN-1 re-opened: the scaled presets hold 0.22 m, below the declared 1 ... 12 wavelength rail (the scaled default too, so the reused widget is
    # already widened by the default's own value); the three entries are back, documented in build_lab/K1/IMPLEMENTATION_NOTES.md
    ("scaled_educational", "tx.pattern_width_m"), ("scaled_educational", "tx.pattern_height_m"), ("scaled_educational", "tx.pattern_diameter_m"),
}


def test_a_preset_loaded_into_a_panel_built_for_the_default_scene_needs_no_new_widening():
    found = set()
    for scale in L.SCALES:
        sts = scale_states(scale)
        for scope in SCOPES16:
            for s in presented(scope, sts[0]):
                if s.kind != "float" or s.widget not in ("slider", "logslider"):
                    continue
                v0 = U.clean_float(float(s.default) / s.scale)
                lo, hi = (s.slider[0], s.slider[1]) if s.slider is not None else U._default_slider(s, v0)[:2]
                for st in sts[1:]:
                    try:
                        v = L.get_field(st, s.path)
                    except L.LabRefusal:
                        continue                                      # a target the preset does not have
                    if v is not None and not inside(float(v) / s.scale, lo, hi):
                        found.add((scale, s.path))
    assert found <= DOCUMENTED_CROSS_PRESET, sorted(found - DOCUMENTED_CROSS_PRESET)
