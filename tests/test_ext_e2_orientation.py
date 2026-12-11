"""Extension E2 - orientation, target direction and per-target pattern factors (fmcwsim.antenna_pattern).

ORACLES: scipy.spatial.transform.Rotation (intrinsic 'ZYX' Euler composition) for the rotation matrix, closed-form
direction cosines and angle-between-vectors computed with numpy dot products for the off-boresight angle, and the
closed-form patterns re-implemented here. Tolerances: rotation arithmetic is a product of three 3x3 matrices of
entries <= 1, so 1e-14 absolute is a few tens of eps (DERIVED margin); pattern values 1e-12 (EMPIRICAL, libm). SYNTHETIC.
"""
import dataclasses
import math

import numpy as np
import pytest
from scipy import special
from scipy.spatial.transform import Rotation

from fmcwsim import antenna_pattern as ap

PI = math.pi
RNG = np.random.default_rng(7)
LAM = 0.125


def test_rotation_matrix_is_proper_and_matches_independent_composition():
    for _ in range(200):
        az, el, roll = RNG.uniform(-PI, PI), RNG.uniform(-PI / 2, PI / 2), RNG.uniform(-PI, PI)
        R = ap.Orientation(az, el, roll).matrix
        assert np.max(np.abs(R.T @ R - np.eye(3))) < 1e-14               # orthogonal
        assert abs(np.linalg.det(R) - 1.0) < 1e-14                       # proper rotation (right-handed)
        ref = Rotation.from_euler("ZYX", [az, -el, roll]).as_matrix()   # intrinsic z(az) then y(-el) then x(roll)
        assert np.max(np.abs(R - ref)) < 1e-14


def test_rotation_matrix_is_read_only():
    R = ap.Orientation(0.1, 0.2, 0.3).matrix
    assert not R.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        ap.Orientation().azimuth_rad = 1.0


@pytest.mark.parametrize("az,el,expect", [
    (0.0, 0.0, (1, 0, 0)), (PI / 2, 0.0, (0, 1, 0)), (-PI / 2, 0.0, (0, -1, 0)), (PI, 0.0, (-1, 0, 0)),
    (0.0, PI / 2, (0, 0, 1)), (0.0, -PI / 2, (0, 0, -1)),
    (PI / 4, 0.0, (math.sqrt(0.5), math.sqrt(0.5), 0)), (0.0, PI / 6, (math.cos(PI / 6), 0, 0.5))])
def test_boresight_mapping_and_sign_conventions(az, el, expect):
    # azimuth turns the boresight toward +y, positive elevation raises it toward +z (stated convention)
    b = ap.Orientation(az, el, 0.7).boresight                              # roll must not move the boresight
    assert np.max(np.abs(b - np.array(expect))) < 1e-14


def test_roll_is_right_handed_about_the_boresight():
    R = ap.Orientation(0.0, 0.0, PI / 2).matrix
    assert np.max(np.abs(R @ np.array([0, 1.0, 0]) - np.array([0, 0, 1.0]))) < 1e-15     # y_A -> z_A
    assert np.max(np.abs(R @ np.array([0, 0, 1.0]) - np.array([0, -1.0, 0]))) < 1e-15    # z_A -> -y_A


def test_frame_round_trip_and_unit_norm_preserved():
    o = ap.Orientation(0.4, -0.3, 1.1)
    v = RNG.normal(size=(50, 3))
    assert np.max(np.abs(o.to_radar_frame(o.to_antenna_frame(v)) - v)) < 1e-14
    assert np.max(np.abs(np.linalg.norm(o.to_antenna_frame(v), axis=1) - np.linalg.norm(v, axis=1))) < 1e-14


def test_orientation_refusals():
    for kw, par in (({"azimuth_rad": float("nan")}, "azimuth_rad"), ({"elevation_rad": 1.7}, "elevation_rad"),
                    ({"roll_rad": float("inf")}, "roll_rad"), ({"azimuth_rad": True}, "azimuth_rad")):
        with pytest.raises(ap.PatternRefusal) as e:
            ap.Orientation(**kw)
        assert e.value.parameter == par


def test_target_direction_from_position_vector():
    g = ap.target_direction([3.0, 4.0, 12.0])
    assert g.range_m == pytest.approx(13.0, rel=1e-15)
    assert np.max(np.abs(g.direction - np.array([3, 4, 12]) / 13.0)) < 1e-15
    assert g.azimuth_rad == pytest.approx(math.atan2(4, 3), abs=1e-15)
    assert g.elevation_rad == pytest.approx(math.asin(12 / 13), abs=1e-15)
    assert not g.direction.flags.writeable and g.label == "SYNTHETIC"
    back = ap.direction_from_angles(g.azimuth_rad, g.elevation_rad)
    assert np.max(np.abs(back - g.direction)) < 1e-15


@pytest.mark.parametrize("bad", [[0, 0, 0], [1, 2], [float("nan"), 1, 1], [1.2e308, 1.2e308, 1.2e308], "abc", [[1, 2, 3]]])
def test_target_direction_refusals(bad):
    with pytest.raises(ap.PatternRefusal) as e:
        ap.target_direction(bad)
    assert e.value.parameter == "position_m"


def test_direction_angle_helpers_round_trip_and_refusals():
    az = RNG.uniform(-PI, PI, 100)
    el = RNG.uniform(-PI / 2, PI / 2, 100)
    a2, e2 = ap.angles_from_direction(ap.direction_from_angles(az, el))
    assert np.max(np.abs(np.angle(np.exp(1j * (a2 - az))))) < 1e-12 and np.max(np.abs(e2 - el)) < 1e-12
    with pytest.raises(ap.PatternRefusal) as e:
        ap.direction_from_angles(0.0, 2.0)
    assert e.value.parameter == "elevation_rad"


def test_off_boresight_angle_matches_dot_product_of_independent_vectors():
    for _ in range(100):
        o = ap.Orientation(RNG.uniform(-PI, PI), RNG.uniform(-1.4, 1.4), RNG.uniform(-PI, PI))
        u = RNG.normal(size=3)
        u /= np.linalg.norm(u)
        ant = ap.PlacedAntenna(ap.CosinePowerPattern(2.0), o)
        bs = np.array([math.cos(o.elevation_rad) * math.cos(o.azimuth_rad), math.cos(o.elevation_rad) * math.sin(o.azimuth_rad),
                       math.sin(o.elevation_rad)])
        want = math.acos(max(-1.0, min(1.0, float(bs @ u))))
        assert abs(ant.off_boresight_angle(u) - want) < 1e-12


def test_pattern_factor_per_target_for_tilted_circular_aperture():
    d = 0.30
    pat = ap.CircularAperturePattern(d, LAM)
    o = ap.Orientation(math.radians(20), math.radians(10), math.radians(33))   # roll irrelevant for an axisymmetric pattern
    ant = ap.PlacedAntenna(pat, o)
    b = ant.orientation.boresight
    assert ant.pattern_factor(b) == pytest.approx(1.0, abs=1e-15)               # a target on the boresight sees the peak
    for off in (0.01, 0.05, 0.12, 0.4):
        # a direction at angle `off` from the boresight, built independently from two vectors perpendicular to it
        t1 = np.cross(b, [0, 0, 1.0])
        t1 /= np.linalg.norm(t1)
        u = math.cos(off) * b + math.sin(off) * t1
        v = PI * d * math.sin(off) / LAM
        want = (2 * special.jv(1, v) / v) ** 2
        assert abs(ant.pattern_factor(u) - want) < 1e-12


def test_roll_about_boresight_swaps_the_rectangular_widths():
    a, b = 0.30, 0.15
    pat = ap.RectangularAperturePattern(a, b, LAM)
    swapped = ap.RectangularAperturePattern(b, a, LAM)
    base = ap.PlacedAntenna(pat)
    rolled = ap.PlacedAntenna(pat, ap.Orientation(0.0, 0.0, PI / 2))
    sw = ap.PlacedAntenna(swapped)
    for _ in range(50):
        u = RNG.normal(size=3)
        u[0] = abs(u[0]) + 1.0
        u /= np.linalg.norm(u)
        assert abs(rolled.pattern_factor(u) - sw.pattern_factor(u)) < 1e-12
    u = ap.direction_from_angles(0.3, 0.0)                                      # off-axis in azimuth: narrow (a) vs wide (b) side
    assert base.pattern_factor(u) < rolled.pattern_factor(u)


def test_target_behind_a_tilted_aperture_is_refused_and_orientation_matters():
    ant = ap.PlacedAntenna(ap.CosinePowerPattern(4), ap.Orientation(PI / 2, 0.0, 0.0))     # boresight toward +y
    assert ant.pattern_factor(np.array([0.0, 1.0, 0.0])) == pytest.approx(1.0, abs=1e-15)
    assert ant.pattern_factor(np.array([1.0, 0.0, 0.0])) < 1e-12              # grazing plane: cos^4(90 deg) ~ 0
    with pytest.raises(ap.PatternRefusal) as e:
        ant.pattern_factor(np.array([0.0, -1.0, 0.0]))
    assert e.value.parameter == "direction"
    with pytest.raises(ap.PatternRefusal) as e:
        ant.pattern_factor(np.array([0.0, 2.0, 0.0]))
    assert e.value.parameter == "direction"


def test_placed_antenna_type_refusals():
    with pytest.raises(ap.PatternRefusal) as e:
        ap.PlacedAntenna("pattern")
    assert e.value.parameter == "pattern"
    with pytest.raises(ap.PatternRefusal) as e:
        ap.PlacedAntenna(ap.CosinePowerPattern(2), orientation=(0, 0, 0))
    assert e.value.parameter == "orientation"

