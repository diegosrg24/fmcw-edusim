"""Extension E2 - radiation patterns (fmcwsim.antenna_pattern): directivity, beamwidth, sidelobes, tabulated data, refusals.

ORACLES (independent of the code under test): the pattern formulas are re-implemented below from the closed forms with
numpy / scipy.special; the solid-angle integrals use a tensor Gauss-Legendre rule in AZIMUTH-ELEVATION coordinates
(the module integrates in off-boresight angle x azimuth-about-boresight), mpmath adaptive quadrature, and exact closed
forms (3/2, 2(n+1), 4/Cin(2 pi)); roots by mpmath.findroot. TOLERANCES: every non-trivial one is DERIVED in the
comment or labelled EMPIRICAL. SYNTHETIC; no hardware statement.
"""
import dataclasses
import math

import mpmath as mp
import numpy as np
import pytest
from scipy import special

from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap

PI = math.pi
RNG = np.random.default_rng(20261127)
mp.mp.dps = 30


# ------------------------------------------------------------------------------------------ independent oracles
def sinc_(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-300
    out[nz] = np.sin(x[nz]) / x[nz]
    return out


def F_rect(u, a, b, lam):
    f = (sinc_(PI * a * u[..., 1] / lam) * sinc_(PI * b * u[..., 2] / lam)) ** 2
    return np.where(u[..., 0] >= 0, f, 0.0)


def F_circ(u, d, lam):
    s = np.sqrt(u[..., 1] ** 2 + u[..., 2] ** 2)
    v = PI * d * s / lam
    vv = np.where(v < 1e-12, 1.0, v)
    f = np.where(v < 1e-12, 1.0, (2.0 * special.jv(1, vv) / vv) ** 2)
    return np.where(u[..., 0] >= 0, f, 0.0)


def F_short(u):
    return 1.0 - u[..., 2] ** 2


def F_half(u):
    z = np.clip(u[..., 2], -1 + 1e-15, 1 - 1e-15)
    return np.cos(0.5 * PI * z) ** 2 / (1.0 - z ** 2)


def F_cos(u, n):
    return np.where(u[..., 0] >= 0, np.clip(u[..., 0], 0, 1) ** n, 0.0)


def random_units(n, hemisphere=False):
    v = RNG.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    if hemisphere:
        v[:, 0] = np.abs(v[:, 0])
    return v


def sphere_integral(F, n_az=700, n_el=700, hemisphere=True):
    """integral F dOmega in azimuth-elevation coordinates (dOmega = cos(el) d az d el), tensor Gauss-Legendre.
    hemisphere=True integrates the front half-space az in [-pi/2, pi/2]."""
    az_lo, az_hi = (-PI / 2, PI / 2) if hemisphere else (-PI, PI)
    xa, wa = np.polynomial.legendre.leggauss(n_az)
    xe, we = np.polynomial.legendre.leggauss(n_el)
    az = 0.5 * (az_hi - az_lo) * xa + 0.5 * (az_hi + az_lo)
    el = 0.5 * PI * xe
    AZ, EL = np.meshgrid(az, el, indexing="ij")
    u = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], axis=-1)
    w = (0.5 * (az_hi - az_lo) * wa)[:, None] * (0.5 * PI * we)[None, :]
    return float(np.sum(F(u) * np.cos(EL) * w))


def mp_root(f, x0):
    return float(mp.findroot(f, x0))


LAM = 0.125                       # 2.4 GHz-like wavelength [m]: an EXAMPLE value


# ------------------------------------------------------------------------------------------ pointwise formulas
@pytest.mark.parametrize("pat,oracle", [
    (ap.RectangularAperturePattern(0.30, 0.15, LAM), lambda u: F_rect(u, 0.30, 0.15, LAM)),
    (ap.RectangularAperturePattern(1.0, 1.0, LAM), lambda u: F_rect(u, 1.0, 1.0, LAM)),
    (ap.CircularAperturePattern(0.22, LAM), lambda u: F_circ(u, 0.22, LAM)),
    (ap.CircularAperturePattern(1.0, LAM), lambda u: F_circ(u, 1.0, LAM)),
    (ap.CosinePowerPattern(3.5), lambda u: F_cos(u, 3.5)),
])
def test_front_half_space_pattern_matches_closed_form(pat, oracle):
    u = random_units(4000, hemisphere=True)
    # both sides are libm-level evaluations of the same closed form: agreement to a few eps of the argument (<= 1e-13 abs)
    assert np.max(np.abs(pat.power_pattern(u) - oracle(u))) < 1e-12


@pytest.mark.parametrize("pat,oracle", [(ap.ShortDipolePattern(), F_short), (ap.HalfWaveDipolePattern(), F_half)])
def test_dipole_pattern_matches_closed_form_everywhere(pat, oracle):
    u = random_units(4000)
    assert np.max(np.abs(pat.power_pattern(u) - oracle(u))) < 1e-9      # F_half oracle clipped at |u_z| = 1 - 1e-15
    assert pat.power_pattern(np.array([0.0, 0.0, 1.0])) == 0.0         # null on the dipole axis
    assert pat.power_pattern(np.array([1.0, 0.0, 0.0])) == 1.0         # boresight: horizontal ring


@pytest.mark.parametrize("pat", [ap.RectangularAperturePattern(0.30, 0.15, LAM), ap.CircularAperturePattern(0.22, LAM),
                                 ap.ShortDipolePattern(), ap.HalfWaveDipolePattern(), ap.CosinePowerPattern(5)])
def test_pattern_normalization_peak_one_at_boresight_and_bounded(pat):
    assert pat.power_pattern(np.array([1.0, 0.0, 0.0])) == 1.0
    u = random_units(20000, hemisphere=True)
    f = pat.power_pattern(u)
    assert f.max() <= 1.0 and f.min() >= 0.0
    assert pat.status.startswith("ANALYTIC IDEALIZATION")
    assert "far field" in pat.validity or "front half-space" in pat.validity


# ------------------------------------------------------------------------------------------ directivity
def test_short_dipole_directivity_exact_three_halves():
    # exact: integral sin^2 dOmega = 8 pi / 3, D = 3/2. Composite Gauss-Legendre (order 16, panels 0.3 rad) on a trig
    # polynomial is exact to rounding: 1e-12.
    p = ap.ShortDipolePattern()
    assert abs(p.directivity() - 1.5) < 1e-12
    assert abs(p.solid_angle_integral() - 8 * PI / 3) < 1e-11


def test_half_wave_dipole_directivity_two_independent_oracles():
    # D = 2 / I, I = int_0^pi cos^2(pi cos(t) / 2) / sin(t) dt (derivation: Omega = 2 pi I), by mpmath adaptive quadrature;
    # cross-check with the closed form D = 4 / Cin(2 pi), Cin(x) = gamma + ln x - Ci(x) (scipy.special.sici).
    I = mp.quad(lambda t: mp.cos(mp.pi * mp.cos(t) / 2) ** 2 / mp.sin(t), [0, mp.pi / 2, mp.pi])
    d_mp = float(2 / I)
    cin = float(mp.euler) + math.log(2 * PI) - special.sici(2 * PI)[1]
    assert abs(d_mp - 4.0 / cin) < 1e-12              # the closed form is consistent with the direct integral
    p = ap.HalfWaveDipolePattern()
    assert abs(p.directivity() - d_mp) / d_mp < 1e-10
    assert 1.640 < p.directivity() < 1.642             # 2.15 dBi


@pytest.mark.parametrize("n", [1.0, 2.0, 4.0, 10.0, 37.0])
def test_cosine_power_directivity_exact_integer_n(n):
    # exact: integral cos^n(theta) dOmega over the front hemisphere = 2 pi / (n + 1), D = 2 (n + 1)
    p = ap.CosinePowerPattern(n)
    assert abs(p.directivity() / (2 * (n + 1)) - 1.0) < 1e-12
    # the generic quadrature (still available for every pattern) agrees with the closed form for n >= 1: the integrand
    # cos^n t sin t is then smooth enough at pi/2 (EMPIRICAL: observed <= 1e-15, asserted 1e-12)
    assert abs(p.quadrature_solid_angle() / (2 * PI / (n + 1)) - 1.0) < 1e-12


@pytest.mark.parametrize("n", [0.2, 0.5, 2.5, 7.3])
def test_cosine_power_closed_form_matches_independent_mpmath_integral_for_any_positive_n(n):
    # E2-R4: the closed form 2 pi / (n + 1) is used for every n > 0 (also 0 < n < 1, where the Gauss-Legendre
    # quadrature is only ~1e-5 accurate). Oracle: mpmath adaptive quadrature of 2 pi int_0^{pi/2} cos^n t sin t dt
    # (tanh-sinh handles the end-point singularity), 30 digits; agreement limited by float64: 1e-14.
    # Isolation fix (regression of the full suite, 2026-11-27): another test module leaves mp.mp.dps = 50 globally; at that precision
    # cos(pi/2) evaluates to a tiny NEGATIVE number and cos(t)**n (non-integer n) became complex (mpc), so float() raised. The SAME integral
    # is evaluated with the substitution u = pi/2 - t (integrand sin(u)**n cos(u) >= 0, sin(0) = 0 exactly) at a LOCAL precision of 30 digits;
    # the oracle value and the 1e-14 tolerance are unchanged.
    with mp.workdps(30):
        om = float(2 * mp.pi * mp.quad(lambda u: mp.sin(u) ** n * mp.cos(u), [0, mp.pi / 2]))
    p = ap.CosinePowerPattern(n)
    assert abs(p.solid_angle_integral() / om - 1.0) < 1e-14
    assert abs(p.directivity() / (2 * (n + 1)) - 1.0) < 1e-14
    assert abs(ap.AntennaModel(p, 1.0).D / (2 * (n + 1)) - 1.0) < 1e-14


def test_cosine_power_generic_quadrature_accuracy_below_one_is_algebraic_and_stated():
    # Cause of the finding E2-R4: for 0 < n < 1 the integrand (pi/2 - t)^n has an end-point singularity and Gauss-Legendre
    # converges only algebraically. The accuracy claim of the module is therefore restricted to n >= 1 for the QUADRATURE
    # (the closed form is used for D). EMPIRICAL: observed 1.7e-5 (n = 0.2), 3.0e-6 (n = 0.5); asserted < 5e-5 and, to
    # show that the claim is not vacuous, > 1e-6 (the quadrature really is that inaccurate there); refinement reduces it.
    for n, hi in ((0.2, 5e-5), (0.5, 1e-5)):
        p = ap.CosinePowerPattern(n)
        exact = 2 * PI / (n + 1)
        e1 = abs(p.quadrature_solid_angle(1) / exact - 1.0)
        e2 = abs(p.quadrature_solid_angle(2) / exact - 1.0)
        assert 1e-6 < e1 < hi and e2 < e1
    p = ap.CosinePowerPattern(2.5)               # smooth enough: EMPIRICAL 1e-8 (observed ~6e-12)
    assert abs(p.quadrature_solid_angle() / (2 * PI / 3.5) - 1.0) < 1e-8


def test_cosine_power_reports_no_discretization_estimate_because_it_is_a_closed_form():
    c = ap.CosinePowerPattern(6).characterize()
    assert c.quadrature_refinement_difference is None and "closed form" in c.not_evaluated["quadrature_refinement_difference"]
    assert abs(c.directivity - 14.0) < 1e-13


@pytest.mark.parametrize("a,b", [(2.5 * LAM, 1.5 * LAM), (10 * LAM, 6 * LAM), (4 * LAM, 4 * LAM)])
def test_rectangular_directivity_vs_independent_azimuth_elevation_quadrature(a, b):
    # EMPIRICAL: converged quadratures of an analytic integrand in two different coordinate systems; observed agreement
    # <= 1e-11; asserted 1e-9.
    p = ap.RectangularAperturePattern(a, b, LAM)
    om = sphere_integral(lambda u: F_rect(u, a, b, LAM))
    assert abs(p.solid_angle_integral() / om - 1.0) < 1e-9


@pytest.mark.parametrize("d", [1.5 * LAM, 3 * LAM, 8 * LAM])
def test_circular_directivity_vs_mpmath(d):
    # Omega = 2 pi int_0^{pi/2} [2 J1(v)/v]^2 sin(t) dt, v = pi d sin(t) / lambda (mpmath, 30 digits)
    f = lambda t: (2 * mp.besselj(1, mp.pi * d * mp.sin(t) / LAM) / (mp.pi * d * mp.sin(t) / LAM)) ** 2 * mp.sin(t) if t != 0 else mp.sin(t)
    pts = list(np.linspace(0, PI / 2, 2 + int(8 * d / LAM)))
    om = 2 * PI * float(mp.quad(f, pts))
    assert abs(ap.CircularAperturePattern(d, LAM).solid_angle_integral() / om - 1.0) < 1e-9   # EMPIRICAL margin


@pytest.mark.parametrize("a_l,b_l", [(30.0, 20.0), (30.0, 30.0)])
def test_narrow_beam_rectangular_directivity_vs_independent_quadrature(a_l, b_l):
    # E2-R5: apertures far above 10 lambda (many sidelobes inside the half-space) need the theta panels and the azimuth
    # points of the module to follow the beam resolution (lambda / d). Oracle: tensor Gauss-Legendre in azimuth-elevation
    # coordinates, 1400 x 1400 points (the sinc^2 integrand has ~ 2 d / lambda = 60 lobes per axis, so >= 20 points per
    # lobe). EMPIRICAL agreement (observed <= 1e-11), asserted 1e-8. The physical-optics value 4 pi a b / lambda^2 is only a
    # sanity bracket (truncation at the half-space edge): within 1 %.
    a, b = a_l * LAM, b_l * LAM
    p = ap.RectangularAperturePattern(a, b, LAM)
    om = sphere_integral(lambda u: F_rect(u, a, b, LAM), n_az=1400, n_el=1400)
    assert abs(p.solid_angle_integral() / om - 1.0) < 1e-8
    assert abs(p.directivity() / (4 * PI * a_l * b_l) - 1.0) < 0.01


def test_narrow_beam_circular_directivity_vs_independent_panel_quadrature():
    # Omega = 2 pi int_0^{pi/2} [2 J1(v)/v]^2 sin(t) dt, v = pi d sin(t) / lambda, d = 30 lambda, by scipy.integrate.quad on
    # 600 panels (each far below one lobe: the first zero of J1 is at t ~ 0.04 rad, panel width 2.6e-3 rad). EMPIRICAL 1e-9.
    from scipy import integrate
    d = 30 * LAM
    f = lambda t: (2 * special.j1(PI * d * math.sin(t) / LAM) / (PI * d * math.sin(t) / LAM)) ** 2 * math.sin(t)
    edges = np.linspace(1e-12, PI / 2, 601)
    om = 2 * PI * sum(integrate.quad(f, lo, hi, epsabs=1e-15, epsrel=1e-13)[0] for lo, hi in zip(edges[:-1], edges[1:]))
    assert abs(ap.CircularAperturePattern(d, LAM).solid_angle_integral() / om - 1.0) < 1e-9


def test_large_aperture_directivity_approaches_physical_optics_limit():
    # Derived limit: int_0^inf [2 J1(v)/v]^2 v dv = 2, so for d >> lambda Omega -> 4 pi / (pi d / lambda)^2 and
    # D -> (pi d / lambda)^2. The truncation of the integral at sin(theta) = 1 removes ~ 2 / (pi V), V = pi d / lambda,
    # of it (DERIVED from the large-argument mean of J1^2); the Jacobian 1/cos(theta) works the other way. Only the
    # TREND is asserted: the relative deviation shrinks as d grows, and is below EMPIRICAL 3 % at d = 10 lambda.
    dev = []
    for ratio in (5.0, 10.0, 20.0):
        d = ratio * LAM
        dev.append(abs(ap.CircularAperturePattern(d, LAM).directivity() / (PI * ratio) ** 2 - 1.0))
    assert dev[0] > dev[1] > dev[2] and dev[1] < 0.03
    devr = []
    for ratio in (5.0, 10.0, 20.0):
        a = ratio * LAM
        devr.append(abs(ap.RectangularAperturePattern(a, a, LAM).directivity() / (4 * PI * ratio ** 2) - 1.0))
    assert devr[0] > devr[1] > devr[2] and devr[1] < 0.06      # EMPIRICAL 6 %; limit D -> 4 pi a b / lambda^2 (Fourier-plane integral)


def test_directivity_matches_independent_literature_agent_numbers():
    # Values DERIVED by the separate literature agent (build_ext/lit_a/scripts/verify_lit_a.py, own code, same model: uniform
    # aperture, isotropic element, front half-space, no obliquity factor), quoted to 5 significant figures, so the
    # tolerance is the rounding of the quoted digits: 1e-4 relative (DERIVED from the print precision).
    L = 0.1
    assert abs(ap.RectangularAperturePattern(10 * L, 10 * L, L).directivity() / 1259.2 - 1.0) < 1e-4
    assert abs(ap.RectangularAperturePattern(4 * L, 4 * L, L).directivity() / (4 * PI * 16) / 1.0077 - 1.0) < 1e-4
    assert abs(ap.CircularAperturePattern(10 * L, L).directivity() / 984.7 - 1.0) < 1e-4

def test_quadrature_refinement_difference_reported_and_small():
    for p in (ap.RectangularAperturePattern(0.3, 0.15, LAM), ap.CircularAperturePattern(0.22, LAM),
              ap.HalfWaveDipolePattern()):
        c = p.characterize()
        assert c.quadrature_refinement_difference is not None and c.quadrature_refinement_difference < 1e-9
        assert c.kinds["quadrature_refinement_difference"] == "estimate"
        # it is the relative difference of the public quadratures at refine 1 and 2 (definition), not a constant
        o1, o2 = p.solid_angle_integral(1), p.solid_angle_integral(2)
        assert c.quadrature_refinement_difference == pytest.approx(abs(o2 - o1) / o2, rel=1e-6, abs=1e-18)


def test_quadrature_refinement_difference_is_not_identically_zero_when_the_quadrature_is_deliberately_coarse():
    # a pattern subclass whose quadrature is intentionally poor (6 azimuth points for a beam with structure in azimuth):
    # the estimate must register it. Oracle: Omega(refine=2) vs Omega(1) computed in this test from the public method.
    class Coarse(ap.RectangularAperturePattern):
        @property
        def n_phi(self):
            return 6
    p = Coarse(10 * LAM, 6 * LAM, LAM)
    o1, o2 = p.solid_angle_integral(1), p.solid_angle_integral(2)
    assert abs(o2 - o1) / o2 > 1e-3
    assert p.characterize().quadrature_refinement_difference == pytest.approx(abs(o2 - o1) / o2, rel=1e-12)


# ------------------------------------------------------------------------------------------ beamwidths
X3_SINC = mp_root(lambda x: mp.sin(x) / x - 1 / mp.sqrt(2), 1.4)                        # sinc(x) = 1/sqrt(2)
V3_AIRY = mp_root(lambda v: 2 * mp.besselj(1, v) / v - 1 / mp.sqrt(2), 1.6)             # 2 J1(v)/v = 1/sqrt(2)


def test_oracle_constants_satisfy_their_defining_equations():
    # the roots are found by mpmath (30 digits); verify the residuals with scipy and the 4-digit values used in the literature
    assert abs(np.sin(X3_SINC) / X3_SINC - 2 ** -0.5) < 1e-14 and abs(2 * special.jv(1, V3_AIRY) / V3_AIRY - 2 ** -0.5) < 1e-14
    assert abs(X3_SINC - 1.3916) < 5e-5 and abs(V3_AIRY - 1.6163) < 5e-5


def test_rectangular_beamwidths_match_closed_form():
    a, b = 0.30, 0.15
    c = ap.RectangularAperturePattern(a, b, LAM).characterize()
    # F = sinc^2 = 1/2 at pi a sin(t) / lambda = x3  ->  full width 2 asin(x3 lambda / (pi a)); brentq tolerance 1e-14
    assert abs(c.beamwidth_azimuth_rad - 2 * math.asin(X3_SINC * LAM / (PI * a))) < 1e-10
    assert abs(c.beamwidth_elevation_rad - 2 * math.asin(X3_SINC * LAM / (PI * b))) < 1e-10
    # classical rule: 0.886 lambda / a (small-angle limit of the closed form), checked to its own accuracy 1 %
    assert abs(c.beamwidth_azimuth_rad / (0.8859 * LAM / a) - 1.0) < 0.01


def test_circular_beamwidth_matches_closed_form_and_is_symmetric():
    d = 0.22
    c = ap.CircularAperturePattern(d, LAM).characterize()
    assert abs(c.beamwidth_azimuth_rad - 2 * math.asin(V3_AIRY * LAM / (PI * d))) < 1e-10
    assert c.beamwidth_azimuth_rad == c.beamwidth_elevation_rad or abs(c.beamwidth_azimuth_rad - c.beamwidth_elevation_rad) < 1e-12


@pytest.mark.parametrize("n", [1.0, 4.0, 12.0])
def test_cosine_power_beamwidth_closed_form(n):
    c = ap.CosinePowerPattern(n).characterize()
    exact = 2 * math.acos(2 ** (-1.0 / n))
    assert abs(c.beamwidth_azimuth_rad - exact) < 1e-10 and abs(c.beamwidth_elevation_rad - exact) < 1e-10


def test_dipole_elevation_beamwidths_and_omnidirectional_azimuth():
    cs = ap.ShortDipolePattern().characterize()
    assert abs(cs.beamwidth_elevation_rad - PI / 2) < 1e-10                       # cos^2(el) = 1/2 at 45 deg
    assert cs.beamwidth_azimuth_rad is None and "beamwidth_azimuth" in cs.not_evaluated
    ch = ap.HalfWaveDipolePattern().characterize()
    el3 = mp_root(lambda e: mp.cos(mp.pi / 2 * mp.sin(e)) ** 2 / mp.cos(e) ** 2 - mp.mpf(1) / 2, 0.68)
    assert abs(ch.beamwidth_elevation_rad - 2 * el3) < 1e-10
    assert abs(math.degrees(ch.beamwidth_elevation_rad) - 78.0) < 0.5            # the well-known 78 degrees
    assert ch.beamwidth_azimuth_rad is None


def test_rolled_orientation_not_needed_for_cuts_but_planes_refuse_unknown_name():
    with pytest.raises(ap.PatternRefusal) as e:
        ap.CosinePowerPattern(2).beamwidth_3db("roll")
    assert e.value.parameter == "plane"


# ------------------------------------------------------------------------------------------ sidelobes
def test_rectangular_first_sidelobe_level_closed_form():
    # sinc^2 cut: first sidelobe at the first positive root of tan x = x; level 20 log10 |sin x / x|
    x1 = mp_root(lambda x: mp.tan(x) - x, 4.5)
    exact = 20 * math.log10(abs(math.sin(x1) / x1))
    c = ap.RectangularAperturePattern(0.30, 0.15, LAM).characterize()
    assert abs(c.sidelobe_azimuth_db - exact) < 1e-8                              # -13.26 dB
    assert abs(exact + 13.2614) < 1e-3
    # the elevation cut of the 1.2 lambda dimension has its first sidelobe beyond the visible region: reported, not invented
    assert c.sidelobe_elevation_db is None and "sidelobe_elevation" in c.not_evaluated


def test_circular_first_sidelobe_level_closed_form():
    # d/dv [J1(v)/v] = -J2(v)/v: the first sidelobe sits at the first zero of J2 (scipy), level 10 log10 (2 J1/v)^2
    v1 = special.jn_zeros(2, 1)[0]
    exact = 10 * math.log10((2 * special.jv(1, v1) / v1) ** 2)
    c = ap.CircularAperturePattern(0.30, LAM).characterize()
    assert abs(c.sidelobe_azimuth_db - exact) < 1e-8 and abs(c.sidelobe_elevation_db - exact) < 1e-8
    assert abs(exact + 17.57) < 5e-3


def test_first_sidelobe_with_many_visible_lobes_large_apertures():
    # E2-R5: at 30 lambda each cut shows ~ 30 lobes; the peak sidelobe is still the FIRST one (sinc^2 and Airy envelopes
    # fall monotonically), so a rule that returned the last visible lobe would give ~ -40 dB instead.
    x1 = mp_root(lambda x: mp.tan(x) - x, 4.5)
    exact_rect = 20 * math.log10(abs(math.sin(x1) / x1))
    c = ap.RectangularAperturePattern(30 * LAM, 30 * LAM, LAM).characterize()
    assert abs(c.sidelobe_azimuth_db - exact_rect) < 1e-8 and abs(c.sidelobe_elevation_db - exact_rect) < 1e-8
    v1 = special.jn_zeros(2, 1)[0]
    exact_circ = 10 * math.log10((2 * special.jv(1, v1) / v1) ** 2)
    c = ap.CircularAperturePattern(30 * LAM, LAM).characterize()
    assert abs(c.sidelobe_azimuth_db - exact_circ) < 1e-8 and abs(c.sidelobe_elevation_db - exact_circ) < 1e-8


def _lobed_f(t):
    """F(t) = cos^2(8 t) g(t) / g(0), g smooth: a floor 0.15, a main-lobe Gaussian and a bump at pi/4. Lobe tops near
    t = pi/8 (low), pi/4 (HIGHEST sidelobe), 3 pi/8 (low, the LAST visible lobe)."""
    g = 0.15 + 0.85 * np.exp(-(t / 0.12) ** 2) + 0.5 * np.exp(-((t - PI / 4) / 0.25) ** 2)
    g0 = 0.15 + 0.85 + 0.5 * math.exp(-((PI / 4) / 0.25) ** 2)
    return np.cos(8.0 * t) ** 2 * g / g0


class _Lobed(ap.AntennaPattern):
    """Test pattern with three sidelobes of different heights (see `_lobed_f`); a function of u_x only."""
    kind = "lobed_test_pattern"
    resolution_rad = 0.05
    theta_support = math.pi / 2

    def _valid(self, u):
        return u[..., 0] >= 0.0

    def _f(self, u):
        return _lobed_f(np.arccos(np.clip(u[..., 0], -1.0, 1.0)))


def test_peak_sidelobe_is_the_highest_not_the_first_nor_the_last_visible_lobe():
    # Oracle: dense scan of the same analytic cut in this test (numpy only), maximum over the sidelobe region beyond the first
    # minimum (t > pi/16, where cos^2(8 t) first vanishes). The scan step 1e-6 rad bounds the level error by the curvature:
    # |F''| <~ 100 -> relative error <= 50 * (5e-7)^2 ~ 1e-11; asserted 1e-8 dB.
    t = np.linspace(PI / 16, PI / 2 - 1e-3, 1_500_001)
    fcut = _lobed_f(t)
    want_db = 10 * math.log10(fcut.max())
    assert abs(t[np.argmax(fcut)] - PI / 4) < 0.1                 # the highest sidelobe is the middle one
    c = _Lobed().characterize()
    assert abs(c.sidelobe_azimuth_db - want_db) < 1e-8 and abs(c.sidelobe_elevation_db - want_db) < 1e-8
    first = 10 * math.log10(np.max(fcut[t < 0.55]))               # first lobe (top near pi/8 ~ 0.39) and the last lobe differ
    last = 10 * math.log10(np.max(fcut[t > 1.0]))
    assert first < want_db - 1.0 and last < want_db - 1.0


def test_patterns_without_sidelobes_report_none():
    for p in (ap.CosinePowerPattern(3), ap.ShortDipolePattern(), ap.HalfWaveDipolePattern()):
        c = p.characterize()
        assert c.sidelobe_azimuth_db is None and c.sidelobe_elevation_db is None


# ------------------------------------------------------------------------------------------ result object contract
def test_characteristics_result_contract():
    c = ap.RectangularAperturePattern(0.3, 0.15, LAM).characterize()
    assert c.label == "SYNTHETIC" and "far field" in c.validity_note
    assert set(c.units) == set(c.kinds) and set(c.kinds.values()) <= {
        "deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate", "representation",
        "realization", "model_prediction"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.directivity = 1.0
    assert abs(c.directivity_dbi - 10 * math.log10(c.directivity)) < 1e-12
    assert abs(c.directivity * c.solid_angle_sr - 4 * PI) < 1e-12


# ------------------------------------------------------------------------------------------ tabulated pattern
def _grid(step_deg, n=6.0, az_deg=(-180, 180), el_deg=(-90, 90)):
    az = np.radians(np.arange(az_deg[0], az_deg[1] + 1e-9, step_deg))
    el = np.radians(np.arange(el_deg[0], el_deg[1] + 1e-9, step_deg))
    AZ, EL = np.meshgrid(az, el)
    cb = np.cos(EL) * np.cos(AZ)
    return az, el, np.where(cb >= 0, np.clip(cb, 0, 1) ** n, 0.0)


def test_tabulated_default_provenance_is_unknown_and_status_says_so():
    az, el, p = _grid(5.0)
    t = ap.TabulatedPattern(az, el, p)
    assert t.provenance == "UNKNOWN" and t.status.startswith("UNKNOWN") and "not a validated model" in t.status
    t2 = ap.TabulatedPattern(az, el, p, provenance="MEASURED", provenance_note="anechoic range, synthetic stand-in")
    assert "MEASURED" in t2.status and "not verified" in t2.status
    with pytest.raises(ap.PatternRefusal) as e:
        ap.TabulatedPattern(az, el, p, provenance="MEASURED")
    assert e.value.parameter == "provenance_note"
    with pytest.raises(ap.PatternRefusal) as e:
        ap.TabulatedPattern(az, el, p, provenance="PUBLISHED", provenance_note="x")
    assert e.value.parameter == "provenance"


def test_tabulated_directivity_converges_to_analytic_with_second_order():
    # n = 1: F = max(cos(theta_b), 0) has a first-derivative kink on the hemisphere edge, so the trapezoid rule on a grid
    # of step h is O(h^2) (DERIVED order). EMPIRICAL: error(5 deg) < 2e-3 and the error ratio between h and h/2 within
    # [3, 5] (second order = 4). The exact value is D = 2 (n + 1) = 4.
    err = []
    for step in (5.0, 2.5):
        az, el, p = _grid(step, 1.0)
        D = ap.TabulatedPattern(az, el, p).directivity()
        err.append(abs(D / 4.0 - 1.0))
    assert err[0] < 2e-3 and 3.0 < err[0] / err[1] < 5.0


def test_tabulated_directivity_of_a_smooth_pattern_is_spectrally_accurate():
    # n = 12 is smooth (the periodic trapezoid rule converges faster than any power of h): EMPIRICAL 1e-8 at 5 degrees
    az, el, p = _grid(5.0, 12.0)
    assert abs(ap.TabulatedPattern(az, el, p).directivity() / 26.0 - 1.0) < 1e-8

def test_tabulated_beamwidth_within_linear_interpolation_bound():
    # cut along azimuth at el = 0 through grid nodes: 1-D linear interpolation, error <= h^2/8 max|F''|, F = cos^n,
    # |F''| <= n^2 (DERIVED: F'' = n(n-1) cos^(n-2) sin^2 - n cos^n); angle error <= that / |F'| at half power, per side.
    n, step = 12.0, 2.0
    az, el, p = _grid(step, n)
    t = ap.TabulatedPattern(az, el, p)
    h = math.radians(step)
    half = math.acos(2 ** (-1 / n))
    slope = n * math.cos(half) ** (n - 1) * math.sin(half)
    bound = 2 * (h ** 2 / 8 * n ** 2) / slope
    got = t.beamwidth_3db("azimuth")
    assert abs(got - 2 * half) <= bound
    assert abs(got - 2 * half) < bound / 5          # the bound is loose (|F''| <= n^2 is a crude cap); real error is smaller


def test_tabulated_partial_coverage_is_not_evaluated_and_model_refuses_without_declaration():
    az, el, p = _grid(5.0, 6.0, az_deg=(-90, 90), el_deg=(-45, 45))
    t = ap.TabulatedPattern(az, el, p)
    assert t.directivity() is None and t.solid_angle_integral() is None
    c = t.characterize()
    assert c.directivity is None and "directivity" in c.not_evaluated and "NOT_EVALUATED" in c.not_evaluated["directivity"]
    with pytest.raises(ap.PatternRefusal) as e:
        ap.AntennaModel(t, 1.0)
    assert e.value.parameter == "directivity"
    m = ap.AntennaModel(t, 0.8, directivity=14.0)
    assert "DECLARED" in m.directivity_source and abs(m.gain - 11.2) < 1e-12
    with pytest.raises(ap.PatternRefusal) as e:
        ap.AntennaModel(t, 0.8, directivity=0.4)                 # below the isotropic floor
    assert e.value.parameter == "directivity"


def test_tabulated_queries_outside_the_grid_are_refused_not_extrapolated():
    az, el, p = _grid(5.0, 6.0, az_deg=(-90, 90), el_deg=(-45, 45))
    t = ap.TabulatedPattern(az, el, p)
    inside = ap.direction_from_angles(0.2, 0.1)
    assert 0.0 < t.power_pattern(inside) < 1.0
    for outside in (ap.direction_from_angles(1.8, 0.0), ap.direction_from_angles(0.0, 0.9), np.array([-1.0, 0.0, 0.0])):
        with pytest.raises(ap.PatternRefusal) as e:
            t.power_pattern(outside)
        assert e.value.parameter == "direction"


def test_tabulated_validation_refusals():
    az, el, p = _grid(10.0, 6.0)
    for bad, par in ((p.T, "power"), (-p, "power"), (np.zeros_like(p), "power")):
        with pytest.raises(ap.PatternRefusal) as e:
            ap.TabulatedPattern(az, el, bad)
        assert e.value.parameter == par
    q = p.copy()
    q[int(np.argmin(np.abs(el))), int(np.argmin(np.abs(az)))] = 0.5          # peak no longer at the boresight node
    with pytest.raises(ap.PatternRefusal) as e:
        ap.TabulatedPattern(az, el, q)
    assert e.value.parameter == "power"
    with pytest.raises(ap.PatternRefusal):
        ap.TabulatedPattern(az[::-1], el, p)
    with pytest.raises(ap.PatternRefusal):
        ap.TabulatedPattern(az + 0.01, el, p)                                  # no node at azimuth 0
    r = p.copy()
    r[0, 3] += 0.01                                                            # pole row not constant
    with pytest.raises(ap.PatternRefusal) as e:
        ap.TabulatedPattern(az, el, r)
    assert e.value.parameter == "power"


def test_tabulated_read_only_arrays():
    az, el, p = _grid(10.0, 6.0)
    t = ap.TabulatedPattern(az, el, p)
    for arr in (t.azimuth_rad, t.elevation_rad, t.power):
        assert not arr.flags.writeable
    p[0, 0] = 99.0                                       # the caller's array is copied, not aliased
    assert t.power.max() <= 1.0


# ------------------------------------------------------------------------------------------ tabulated: E2-R1 .. E2-R3
def _table(n, step_deg):
    """full-sphere table of F = cos^n(theta_b) (front half-space) on a uniform grid; exact D = 2 (n + 1)."""
    az = np.radians(np.linspace(-180.0, 180.0, int(round(360 / step_deg)) + 1))
    el = np.radians(np.linspace(-90.0, 90.0, int(round(180 / step_deg)) + 1))
    AZ, EL = np.meshgrid(az, el)
    cb = np.cos(EL) * np.cos(AZ)
    return az, el, np.where(cb > 0, np.clip(cb, 0, 1) ** n, 0.0)


def _nodal_omega_ref(az, el, p):
    """independent nodal trapezoid: explicit double sum (no numpy.trapezoid)."""
    tot = 0.0
    for i in range(len(el) - 1):
        for j in range(len(az) - 1):
            f = lambda ii, jj: p[ii, jj] * math.cos(el[ii])
            tot += 0.25 * (az[j + 1] - az[j]) * (el[i + 1] - el[i]) * (f(i, j) + f(i, j + 1) + f(i + 1, j) + f(i + 1, j + 1))
    return tot


def _bilinear_ref(az, el, p, a, e):
    j = min(max(int(np.searchsorted(az, a, side="right")) - 1, 0), len(az) - 2)
    i = min(max(int(np.searchsorted(el, e, side="right")) - 1, 0), len(el) - 2)
    s, t = (a - az[j]) / (az[j + 1] - az[j]), (e - el[i]) / (el[i + 1] - el[i])
    return (1 - t) * ((1 - s) * p[i, j] + s * p[i, j + 1]) + t * ((1 - s) * p[i + 1, j] + s * p[i + 1, j + 1])


def _interpolant_omega_ref(az, el, p, order=8):
    """independent integral of the bilinear interpolant: tensor Gauss-Legendre of the explicit bilinear formula times
    cos(elevation) on every cell (the integrand is a polynomial times a cosine: exact to ~1e-16 at 8 points)."""
    x, w = np.polynomial.legendre.leggauss(order)
    tot = 0.0
    for i in range(len(el) - 1):
        e = 0.5 * (el[i + 1] - el[i]) * x + 0.5 * (el[i + 1] + el[i])
        we = 0.5 * (el[i + 1] - el[i]) * w
        for j in range(len(az) - 1):
            a = 0.5 * (az[j + 1] - az[j]) * x + 0.5 * (az[j + 1] + az[j])
            wa = 0.5 * (az[j + 1] - az[j]) * w
            val = np.array([[_bilinear_ref(az, el, p, aa, ee) for aa in a] for ee in e])
            tot += float(np.sum(val * np.cos(e)[:, None] * we[:, None] * wa[None, :]))
    return tot


def test_tabulated_single_direction_returns_a_python_float_everywhere():
    # E2-R1: RegularGridInterpolator gives shape (1,) for one point; the module must give a 0-d result (float).
    az, el, p = _table(6.0, 10.0)
    t = ap.TabulatedPattern(az, el, p)
    d = ap.direction_from_angles(0.31, -0.12)
    f = t.power_pattern(d)
    assert type(f) is float
    assert abs(f - _bilinear_ref(az, el, t.power, 0.31, -0.12)) < 1e-14          # independent bilinear formula
    assert type(ap.PlacedAntenna(t).pattern_factor(d)) is float
    m = ap.AntennaModel(t, 0.9)
    assert type(m.gain_toward(d)) is float and type(m.eirp_toward(2.0, d)) is float
    assert abs(m.gain_toward(d) - m.gain * f) < 1e-14
    # array shapes follow the leading axes of the query
    u = ap.direction_from_angles(np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.0, 0.1, -0.1, 0.2]))
    assert t.power_pattern(u).shape == (4,) and t.power_pattern(u.reshape(2, 2, 3)).shape == (2, 2)
    assert t.power_pattern(u[:1]).shape == (1,)
    got = t.power_pattern(u)
    want = [_bilinear_ref(az, el, t.power, a, e) for a, e in zip((0.1, 0.2, 0.3, 0.4), (0.0, 0.1, -0.1, 0.2))]
    assert np.max(np.abs(got - want)) < 1e-14


def test_tabulated_pattern_works_in_effective_target_reflection():
    az, el, p = _table(6.0, 10.0)
    t = ap.TabulatedPattern(az, el, p)
    d = ap.direction_from_angles(0.31, -0.12)
    eff = ap.effective_target_reflection(0.7 * np.exp(0.4j), t, ap.PlacedAntenna(t, ap.Orientation(0.1, 0.0, 0.0)), d, 0.8)
    f_t = _bilinear_ref(az, el, t.power, 0.31, -0.12)
    d_rx = ap.Orientation(0.1, 0.0, 0.0).to_antenna_frame(d)
    f_r = _bilinear_ref(az, el, t.power, math.atan2(d_rx[1], d_rx[0]), math.asin(d_rx[2]))
    assert type(eff.pattern_factor_tx) is float and type(eff.pattern_factor_rx) is float
    assert abs(eff.pattern_factor_tx - f_t) < 1e-14 and abs(eff.pattern_factor_rx - f_r) < 1e-14
    assert abs(eff.gamma_eff - 0.7 * np.exp(0.4j) * math.sqrt(f_t * f_r * 0.8)) < 1e-14


def test_tabulated_interpolant_solid_angle_matches_independent_cell_quadrature_nonuniform_grid():
    # the exact integral of the bilinear interpolant (derived closed form per strip) against a tensor Gauss-Legendre of the
    # explicit bilinear formula, on a NON-uniform full-sphere grid with a random table (poles constant, seam equal).
    az = np.array([-PI, -2.0, -0.7, -0.2, 0.0, 0.5, 1.7, 2.6, PI])
    el = np.array([-PI / 2, -1.0, -0.4, 0.0, 0.3, 0.9, 1.3, PI / 2])
    p = RNG.uniform(0.0, 1.0, size=(el.size, az.size))
    p[:, -1] = p[:, 0]
    p[0, :] = p[0, 0]
    p[-1, :] = p[-1, 0]
    p[np.argmin(np.abs(el)), np.argmin(np.abs(az))] = 1.2                      # the maximum sits at the boresight node
    t = ap.TabulatedPattern(az, el, p)
    ref = _interpolant_omega_ref(az, el, t.power)
    assert abs(t.interpolant_solid_angle() / ref - 1.0) < 1e-12                # EMPIRICAL: observed ~1e-15
    assert abs(t._nodal_omega(az, el, t.power) / _nodal_omega_ref(az, el, t.power) - 1.0) < 1e-13


def test_tabulated_coarse_grid_estimate_on_a_nonuniform_grid_with_an_even_node_count():
    # every-second-node subgrid must keep the LAST node (the +pi seam and the +pi/2 pole) when the node count is even:
    # az has 10 nodes (indices 0,2,4,6,8 and the appended 9), el has 8 (0,2,4,6 and the appended 7). F = cos^2(theta_b) in
    # front plus a 0.3 cos^2 back lobe, so that the strip next to the +pi seam carries power (a dropped last node is visible).
    az = np.array([-PI, -2.3, -1.5, -0.8, 0.0, 0.5, 1.1, 1.8, 2.5, PI])
    el = np.array([-PI / 2, -1.1, -0.5, 0.0, 0.35, 0.8, 1.3, PI / 2])
    AZ, EL = np.meshgrid(az, el)
    cb = np.cos(EL) * np.cos(AZ)
    p = np.where(cb > 0, cb ** 2, 0.3 * cb ** 2)
    t = ap.TabulatedPattern(az, el, p)
    assert min(t.samples_per_halfpower_beamwidth().values()) >= ap.MIN_SAMPLES_PER_HPBW
    c = t.characterize()
    ia, ie = [0, 2, 4, 6, 8, 9], [0, 2, 4, 6, 7]
    om_c = _nodal_omega_ref(az[ia], el[ie], t.power[np.ix_(ie, ia)])
    om_f = _nodal_omega_ref(az, el, t.power)
    assert abs(c.solid_angle_sr / om_f - 1.0) < 1e-13
    assert c.quadrature_refinement_difference == pytest.approx(abs(om_c - om_f) / om_f, rel=1e-10)
    assert c.quadrature_refinement_difference > 1e-3 and abs(t.interpolant_solid_angle() / _interpolant_omega_ref(az, el, t.power) - 1.0) < 1e-12


def test_tabulated_nodal_directivity_is_not_the_interpolant_directivity_and_the_difference_is_known():
    # E2-R2: reviewer's case, cos^200 on a 10-degree grid: nodal trapezoid 345.37, bilinear interpolant 346.25 (own dense
    # quadrature of power_pattern, 4 digits), exact analytic 402. The beam is NOT resolved here (see the guard below), so D is
    # NOT_EVALUATED by the module; the two integrals are still available for inspection.
    az, el, p = _table(200.0, 10.0)
    t = ap.TabulatedPattern(az, el, p)
    d_int = 4 * PI / t.interpolant_solid_angle()
    assert abs(d_int - 346.252) < 5e-3
    d_nod = 4 * PI / t._nodal_omega(t.azimuth_rad, t.elevation_rad, t.power)
    assert abs(d_nod - 345.37) < 5e-3 and d_nod != d_int
    # an isotropic table: the interpolant integral is exactly 4 pi (D = 1), the nodal trapezoid is not (O(h^2), 30 deg grid)
    az, el, p = _table(0.0, 30.0)
    t = ap.TabulatedPattern(az, el, np.where(p >= 0, 1.0, 1.0))
    assert abs(t.interpolant_solid_angle() - 4 * PI) < 1e-12
    assert abs(t.directivity() - 1.0) > 0.02                                  # observed 1.0235


def test_tabulated_under_resolved_beam_is_not_evaluated_with_a_reason():
    # E2-R2: cos^200 on 10 deg (D off by -14 %), cos^2000 on 5 deg (D off by -59 %): the grid has ~1 step per half-power
    # width. The module must refuse to give D (NOT_EVALUATED), say why, and AntennaModel must demand a declared D.
    for n, step in ((200.0, 10.0), (2000.0, 5.0)):
        az, el, p = _table(n, step)
        t = ap.TabulatedPattern(az, el, p)
        hp = 2 * math.acos(2 ** (-1 / n))                                       # exact half-power width of cos^n
        spb = t.samples_per_halfpower_beamwidth()
        assert spb["azimuth"] < ap.MIN_SAMPLES_PER_HPBW and spb["elevation"] < ap.MIN_SAMPLES_PER_HPBW
        assert spb["azimuth"] > 0.9 and hp < 2 * math.radians(step)       # an unresolved beam: about one step per half-power width
        assert t.directivity() is None and t.solid_angle_integral() is None
        c = t.characterize()
        assert c.directivity is None and c.quadrature_refinement_difference is None
        assert "does not resolve the beam" in c.not_evaluated["directivity"] and "NOT_EVALUATED" in c.not_evaluated["directivity"]
        with pytest.raises(ap.PatternRefusal) as e:
            ap.AntennaModel(t, 1.0)
        assert e.value.parameter == "directivity" and "resolve" in str(e.value)
        m = ap.AntennaModel(t, 1.0, directivity=2 * (n + 1))                     # a declared D is accepted (and labelled)
        assert "DECLARED" in m.directivity_source


def test_tabulated_resolved_beam_directivity_and_estimate():
    # half-power width spanned by >= 1.5 steps: D evaluated. EMPIRICAL accuracy: the Gaussian-beam MODEL proxy
    # exp(-2 pi^2 (s/h)^2), s = HPBW / (2 sqrt(2 ln 2)), times 5 (observed 2 times the proxy at 1.87 steps per HPBW, the only
    # case here where the proxy is above rounding), plus a rounding floor 1e-12 (observed <= 1e-13).
    cases = []
    for n, step in ((200.0, 5.0), (200.0, 3.0), (200.0, 2.0), (2000.0, 1.0)):
        az, el, p = _table(n, step)
        t = ap.TabulatedPattern(az, el, p)
        r = t.samples_per_halfpower_beamwidth()["azimuth"]
        assert r >= ap.MIN_SAMPLES_PER_HPBW
        proxy = math.exp(-2 * PI ** 2 * (r / (2 * math.sqrt(2 * math.log(2)))) ** 2)
        c = t.characterize()
        err = abs(c.directivity / (2 * (n + 1)) - 1.0)
        assert err < 5 * proxy + 1e-12
        assert c.samples_per_hpbw_azimuth == r and c.kinds["samples_per_hpbw_azimuth"] == "indicator"
        # the coarse-grid estimate (every second node, first and last kept) recomputed independently
        az2 = np.append(az[:-1:2], az[-1]) if (len(az) - 1) % 2 else az[::2]
        el2 = np.append(el[:-1:2], el[-1]) if (len(el) - 1) % 2 else el[::2]
        ia = [int(np.argmin(np.abs(az - a))) for a in az2]
        ie = [int(np.argmin(np.abs(el - e))) for e in el2]
        om_c = _nodal_omega_ref(az2, el2, t.power[np.ix_(ie, ia)])
        om_f = _nodal_omega_ref(az, el, t.power)
        assert abs(c.solid_angle_sr / om_f - 1.0) < 1e-12
        assert c.quadrature_refinement_difference == pytest.approx(abs(om_c - om_f) / om_f, rel=1e-9, abs=1e-15)
        cases.append((r, c.quadrature_refinement_difference))
    assert cases[0][1] > 1e-3 and cases[2][1] < 1e-8                            # the estimate tracks the resolution


def test_tabulated_samples_per_hpbw_matches_independent_half_power_point_of_the_linear_interpolant():
    # cut along azimuth at el = 0 through grid nodes: the interpolant is piecewise linear, so the half-power point is
    # found exactly by bisection on the explicit formula; the module's ratio is (2 x that point) / (largest step in +-HPBW).
    n, step = 200.0, 3.0
    az, el, p = _table(n, step)
    t = ap.TabulatedPattern(az, el, p)
    i0 = int(np.argmin(np.abs(el)))
    row = t.power[i0]
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _bilinear_ref(az, el, t.power, mid, 0.0) > 0.5 else (lo, mid)
    want = 2 * lo / math.radians(step)
    assert abs(t.samples_per_halfpower_beamwidth()["azimuth"] - want) < 1e-9
    assert row[np.argmin(np.abs(az))] == 1.0


def test_tabulated_refine_does_not_exist_and_is_refused_not_ignored():
    # E2-R2: refine was silently ignored (the estimate was identically 0.0)
    az, el, p = _table(6.0, 10.0)
    t = ap.TabulatedPattern(az, el, p)
    with pytest.raises(ap.PatternRefusal) as e:
        t.solid_angle_integral(refine=2)
    assert e.value.parameter == "refine"
    for bad in (0, -1, 1.5):
        with pytest.raises(ap.PatternRefusal) as e:
            t.solid_angle_integral(refine=bad)
        assert e.value.parameter == "refine"
    with pytest.raises(ap.PatternRefusal) as e:
        ap.RectangularAperturePattern(0.3, 0.15, LAM).solid_angle_integral(refine=0)
    assert e.value.parameter == "refine"


def test_tabulated_azimuth_seam_must_be_consistent():
    # E2-R3: columns at -pi and +pi are the same meridian. Inconsistent values would make F depend on the sign of a zero
    # y-component (arctan2(+-0, -1) = +-pi).
    az, el, p = _table(2.0, 10.0)
    j = int(np.argmin(np.abs(el)))
    bad = p.copy()
    bad[j, 0] = 0.2                                           # (el = 0, az = -pi) differs from (el = 0, az = +pi)
    with pytest.raises(ap.PatternRefusal) as e:
        ap.TabulatedPattern(az, el, bad)
    assert e.value.parameter == "power" and "seam" in str(e.value)
    bad2 = p.copy()
    bad2[j, -1] = p[j, -1] + 1e-9                             # a tiny mismatch is also refused (tolerance 1e-12)
    with pytest.raises(ap.PatternRefusal):
        ap.TabulatedPattern(az, el, bad2)
    ok = p.copy()
    ok[j, 0] = ok[j, -1] = 0.2
    t = ap.TabulatedPattern(az, el, ok)
    assert t.power_pattern(np.array([-1.0, 0.0, 0.0])) == t.power_pattern(np.array([-1.0, -0.0, 0.0])) == pytest.approx(0.2, abs=1e-15)
    # a table that does not span -pi..pi has no seam: columns are not compared
    azp, elp, pp = _table(2.0, 10.0)
    sel = (azp >= -PI / 2 - 1e-9) & (azp <= PI / 2 + 1e-9)
    part = pp[:, sel].copy()
    part[3, -1] = 0.123
    ap.TabulatedPattern(azp[sel], elp, part)


# ------------------------------------------------------------------------------------------ refusals
def test_analytic_pattern_parameter_refusals_name_the_parameter():
    cases = [(lambda: ap.RectangularAperturePattern(0.05, 0.3, LAM), "width_m"),
             (lambda: ap.RectangularAperturePattern(0.3, 0.05, LAM), "height_m"),
             (lambda: ap.RectangularAperturePattern(-0.3, 0.3, LAM), "width_m"),
             (lambda: ap.RectangularAperturePattern(0.3, 0.3, 0.0), "wavelength_m"),
             (lambda: ap.RectangularAperturePattern(0.3, float("nan"), LAM), "height_m"),
             (lambda: ap.CircularAperturePattern(0.05, LAM), "diameter_m"),
             (lambda: ap.CircularAperturePattern(True, LAM), "diameter_m"),
             (lambda: ap.CosinePowerPattern(0.0), "n"),
             (lambda: ap.CosinePowerPattern(-2.0), "n")]
    for make, par in cases:
        with pytest.raises(ap.PatternRefusal) as e:
            make()
        assert e.value.parameter == par and isinstance(e.value, ValueError)


def test_non_unit_and_malformed_directions_are_refused():
    p = ap.CosinePowerPattern(2)
    for bad in (np.array([2.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.5]), np.array([1.0, 0.0, 1e-4]),
                np.array([np.nan, 0.0, 0.0]), np.array([1.0, 0.0]), np.zeros(3)):
        with pytest.raises(ap.PatternRefusal) as e:
            p.power_pattern(bad)
        assert e.value.parameter == "direction"
    assert p.power_pattern(np.array([1.0 + 5e-10, 0.0, 0.0])) == 1.0           # within the declared 1e-9 unit tolerance


def test_directions_behind_the_aperture_are_refused_for_front_half_space_patterns_only():
    behind = np.array([-1.0, 0.0, 0.0])
    for p in (ap.RectangularAperturePattern(0.3, 0.15, LAM), ap.CircularAperturePattern(0.22, LAM), ap.CosinePowerPattern(3)):
        with pytest.raises(ap.PatternRefusal) as e:
            p.power_pattern(behind)
        assert e.value.parameter == "direction"
        assert bool(p.is_valid_direction(behind)) is False
        assert p.power_pattern(np.array([0.0, 1.0, 0.0])) >= 0.0                # the grazing plane is allowed
    assert ap.ShortDipolePattern().power_pattern(behind) == 1.0                  # the dipole radiates all around


def test_efficiency_and_directivity_floor_refusals():
    p = ap.RectangularAperturePattern(0.3, 0.15, LAM)
    for eta in (0.0, -0.1, 1.0000001, float("nan"), float("inf"), True):
        with pytest.raises(ap.PatternRefusal) as e:
            ap.AntennaModel(p, eta)
        assert e.value.parameter == "efficiency"
    with pytest.raises(ap.PatternRefusal) as e:
        ap.AntennaModel(p, 1.0, directivity=20.0)                                # computed value exists: no second one
    assert e.value.parameter == "directivity"
    with pytest.raises(ap.PatternRefusal) as e:
        ap.AntennaModel("not a pattern")
    assert e.value.parameter == "pattern"


# ------------------------------------------------------------------------------------------ gain, EIRP, power balance
@pytest.mark.parametrize("pat,hemi", [(ap.RectangularAperturePattern(0.30, 0.15, LAM), True),
                                      (ap.CircularAperturePattern(0.22, LAM), True),
                                      (ap.HalfWaveDipolePattern(), False), (ap.ShortDipolePattern(), False),
                                      (ap.CosinePowerPattern(8), True)])
@pytest.mark.parametrize("eta", [1.0, 0.65])
def test_power_balance_with_independent_numerical_integrals(pat, hemi, eta):
    # radiated power = eta P_t and mean gain over the sphere = eta, evaluated with the tensor Gauss-Legendre rule of this
    # file (azimuth-elevation coordinates) and the PUBLIC pattern evaluator. EMPIRICAL tolerance 2e-9 (two converged
    # quadratures; observed <= 1e-11).
    m = ap.AntennaModel(pat, eta)
    Pt = 1.7
    P_rad = sphere_integral(lambda u: m.eirp_toward(Pt, u) / (4 * PI), hemisphere=hemi)
    assert abs(P_rad / (eta * Pt) - 1.0) < 2e-9
    assert abs(m.radiated_power(Pt) - eta * Pt) < 1e-15
    mean_gain = sphere_integral(lambda u: m.gain_toward(u), hemisphere=hemi) / (4 * PI)
    assert abs(mean_gain / eta - 1.0) < 2e-9
    assert abs(m.radiated_power_from_pattern(Pt) / (eta * Pt) - 1.0) < 1e-12
    assert m.eirp(Pt) == pytest.approx(m.gain * Pt, rel=1e-15)
    # D independent of the module's own D: from the independent integral
    D_ind = 4 * PI / sphere_integral(lambda u: pat.power_pattern(u), hemisphere=hemi)
    assert abs(m.D / D_ind - 1.0) < 2e-9
    assert m.gain_dbi == pytest.approx(10 * math.log10(eta * D_ind), abs=1e-7)


def test_gain_is_efficiency_times_directivity_and_consistent_with_stage2_config():
    for pat in (ap.RectangularAperturePattern(0.30, 0.15, LAM), ap.CircularAperturePattern(0.22, LAM), ap.CosinePowerPattern(8)):
        for eta in (1.0, 0.7, 0.05):
            m = ap.AntennaModel(pat, eta)
            cfg = m.antenna_config()
            assert isinstance(cfg, an.AntennaConfig)
            assert cfg.efficiency == eta and abs(cfg.gain / m.gain - 1.0) < 1e-13
            assert abs(cfg.directivity / m.D - 1.0) < 1e-13
            assert cfg.gain_dbi == pytest.approx(m.gain_dbi, abs=1e-12)
            # AntennaConfig.from_gain(G [dBi], eta) must give the same D (the 'gain_dbi' convention of Stage 2)
            cfg2 = an.AntennaConfig.from_gain(m.gain_dbi, eta)
            assert abs(cfg2.directivity / m.D - 1.0) < 1e-12 and abs(cfg2.gain / m.gain - 1.0) < 1e-12
            assert m.D >= 1.0 and m.gain <= m.D


def test_eirp_and_directional_eirp_are_consistent():
    m = ap.AntennaModel(ap.CircularAperturePattern(0.22, LAM), 0.8)
    Pt = 2.0
    u = ap.direction_from_angles(0.05, 0.02)
    assert m.eirp_toward(Pt, u) == pytest.approx(m.eirp(Pt) * m.pattern.power_pattern(u), rel=1e-14)
    assert m.eirp_toward(Pt, np.array([1.0, 0.0, 0.0])) == pytest.approx(m.eirp(Pt), rel=1e-14)
    assert m.eirp_toward(Pt, u) <= m.eirp(Pt)
    with pytest.raises(ap.PatternRefusal) as e:
        m.eirp(-1.0)
    assert e.value.parameter == "P_t"


def test_far_field_indicator_reuses_receiver_rule():
    lam, d = LAM, 0.30
    thr = max(2 * d * d / lam, 10 * lam)                  # receiver.py rule: max(2 d^2 / lambda, N_LAMBDA lambda), N_LAMBDA = 10
    ind = ap.far_field_indicator(d, lam, 5.0)
    assert ind.threshold_m == pytest.approx(thr, rel=1e-15) and ind.in_far_field is True
    assert ap.far_field_indicator(d, lam, 0.9 * thr).in_far_field is False
    assert ap.far_field_indicator(d, lam, thr).in_far_field is True
    with pytest.raises(ap.PatternRefusal) as e:
        ap.far_field_indicator(-1.0, lam, 5.0)
    assert e.value.parameter == "aperture_size_m"
    assert ap.RectangularAperturePattern(0.3, 0.15, LAM).aperture_size_m == 0.3
    assert ap.CosinePowerPattern(3).aperture_size_m is None                     # not declared: not evaluated, not guessed


def test_receive_config_fixes_polarization_and_carries_gain_and_aperture():
    m = ap.AntennaModel(ap.CircularAperturePattern(0.22, LAM), 0.9)
    cfg = m.receive_config(2.4e9)
    assert abs(cfg.gain / m.gain - 1.0) < 1e-15 and cfg.polarization == 1.0 and cfg.aperture_size_m == 0.22
    assert cfg.law == "constant_gain" and cfg.f_ref_hz == 2.4e9
    with pytest.raises(ap.PatternRefusal) as e:
        m.receive_config(2.4e9, polarization=0.5)
    assert e.value.parameter == "polarization"


def test_from_frequency_constructors_use_c_over_f():
    f = 2.4e9
    p = ap.RectangularAperturePattern.from_frequency(0.3, 0.15, f)
    assert p.wavelength_m == pytest.approx(299792458.0 / f, rel=1e-15)
    q = ap.CircularAperturePattern.from_frequency(0.22, f)
    assert q.wavelength_m == p.wavelength_m
    with pytest.raises(ap.PatternRefusal):
        ap.CircularAperturePattern.from_frequency(0.22, 0.0)




