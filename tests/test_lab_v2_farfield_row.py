"""V2 fix V1-01: one far-field number per concept. On the educationally scaled scene with an ACCEPTED transmit aperture, the 'far-field distance' rows of scopes 2 and 3 (and the
R_ff line of the power-distance plot) show the threshold of the refusal L-PATTERN-FARFIELD, R_ff = max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)), f_hi = f_max (c + v_pk) / (c - v_pk),
which is the equation lab_text_a prints beside the row; the laboratory-class scene keeps 2 d^2 / lambda(f0). The oracle is the closed form written here from the raw state fields
(independent of lab_core / lab_compute_a). SYNTHETIC."""
import math

import pytest

import test_lab_compute_a_common as K
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_a as A
from fmcwsim import lab_core as L

N_LAMBDA = 10.0          # PROJECT CONVENTION (receiver.N_LAMBDA), restated by the refusal text and by lab_text_a._R_FF_DERIVED_LATEX


def closed_form_rff(st, d):
    """max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)) from the raw fields; the scaled default target oscillates: v_pk = 2 pi f_m x_r."""
    c = st.propagation.c_mps
    v_pk = 0.0
    for t in st.targets.enabled:
        assert t.motion in ("oscillating", "static")
        v_pk = max(v_pk, 2.0 * math.pi * t.osc_frequency_hz * t.osc_amplitude_m if t.motion == "oscillating" else 0.0)
    f_hi = (st.generator.f0_hz + st.generator.bandwidth_hz) * (c + v_pk) / (c - v_pk)
    lam_hi = c / f_hi
    return max(2.0 * d * d / lam_hi, N_LAMBDA * lam_hi)


def aperture(scale, d, r):
    s = L.default_state(scale)
    return L.set_fields(s, [("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", d), ("tx.pattern_height_m", d), ("targets[t1].range_m", r)])


def refused_b2(st):
    return [f.id for f in L.validate(st).blocks["B2"].findings if f.status == "REFUSED"]


def derived(st, scope):
    run = C.ChainRunner().run(st, "B4", explicit=True)
    return A.derived_quantities(scope, st, run)


def test_scaled_far_field_rows_equal_the_refusal_threshold():
    st = aperture("scaled_educational", 1.0, 12.0)
    r_ff = closed_form_rff(st, 1.0)
    assert 10.0 < r_ff < 10.02                                                     # ~10.0075 m (review V1: build_lab/V/review/review_farfield_numbers.out.txt)
    assert refused_b2(st) == []                                                    # accepted: R_min = 12 - x_r > R_ff
    for scope in ("scope2_tx", "scope3_propagation"):
        row = derived(st, scope)["r_far_field"]
        assert row.value == pytest.approx(r_ff, rel=1e-12) and row.unit == "m" and row.status == "MODEL", (scope, row)
        assert "L-PATTERN-FARFIELD" in row.note and "lambda(f_hi)" in row.note
        assert row.value != pytest.approx(2.0 * 1.0 ** 2 / (st.propagation.c_mps / st.generator.f0_hz), rel=1e-3)    # not the f0 form (2.0 m) that contradicted its equation


def test_the_row_is_the_boundary_of_the_refusal():
    st = aperture("scaled_educational", 1.0, 12.0)
    x_r = st.targets.enabled[0].osc_amplitude_m
    r_ff = closed_form_rff(st, 1.0)
    inside = L.set_field(st, "targets[t1].range_m", r_ff + x_r - 1e-6)          # R_min just below the row value: refused
    outside = L.set_field(st, "targets[t1].range_m", r_ff + x_r + 1e-6)         # R_min just above: accepted
    assert refused_b2(inside) == ["L-PATTERN-FARFIELD"] and refused_b2(outside) == []
    assert derived(outside, "scope2_tx")["r_far_field"].value == pytest.approx(r_ff, rel=1e-12)


def test_power_distance_line_and_pattern_plot_use_the_same_number():
    st = aperture("scaled_educational", 1.0, 12.0)
    r_ff = closed_form_rff(st, 1.0)
    p3 = K.pd("b3.power_distance", st)
    vl = [a for a in p3.annotations if a.kind == "vline"]
    assert len(vl) == 1 and vl[0].x == pytest.approx(r_ff, rel=1e-12) and "lambda(f_hi)" in vl[0].text      # inside the default sweep 3 ... 48 m
    assert p3.derived["r_far_field"].value == pytest.approx(r_ff, rel=1e-12)
    assert not any("far field" in w for w in p3.warnings)                           # accepted state: no target inside R_ff
    p2 = K.pd("b2.pattern", st)
    assert p2.derived["r_far_field"].value == pytest.approx(r_ff, rel=1e-12)
    assert all(a.status != "DERIVED_CONDITIONAL" for a in p2.annotations)


def test_lab_class_scene_keeps_two_d_squared_over_lambda_f0():
    st = aperture("lab_class_example", 0.22, 1.5)
    r0 = 2.0 * 0.22 ** 2 / (st.propagation.c_mps / st.generator.f0_hz)            # 0.6934 m
    for scope in ("scope2_tx", "scope3_propagation"):
        row = derived(st, scope)["r_far_field"]
        assert row.value == pytest.approx(r0, rel=1e-12) and row.status == "MODEL" and "2 d^2 / lambda" in row.note, scope
