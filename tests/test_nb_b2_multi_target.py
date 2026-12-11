"""Increment 3.4: several stationary point targets, coherent superposition at the aperture plane (SYNTHETIC).
Predictions K1-K14 of docs/reviews/3.4_multi_target_validation.md, section 5 (committed before the first run).
Oracles: exact rationals (the Fraction phase laws of the reviewed 3.3 test module), closed forms, Richards (2.51)."""
import cmath
import itertools
import math
from fractions import Fraction as F

import numpy as np
import pytest

import test_nb_b2_moving_target as M3            # exact oracles and EXAMPLE objects of increment 3.3 (reviewed)
from fmcwsim import moving_target as mv
from fmcwsim import multi_target as mt
from fmcwsim import radar_equation as rq
from fmcwsim import target as tg

EPS, TWO_PI, C0 = M3.EPS, M3.TWO_PI, M3.C0
SAW, TRI, SFCW, CW = M3.SAW, M3.TRI, M3.SFCW, M3.CW
P = tg.PointTarget
WAVES = [(CW, "vco"), (SAW, "vco"), (SAW, "reset"), (TRI, "vco"), (SFCW, "continuous"), (SFCW, "reset"),
         (SFCW, "coherent")]
THREE = [(P(1.5, 1.0), 1.0), (P(1.62, 0.7 * cmath.exp(1j)), 2.0), (P(2.31, 0.4 * cmath.exp(-2j)), 0.5)]
# interior local instants (not near a boundary, past the first tau) for each waveform
X_IN = {"CW": (0.0031, 0.0123), "SAW": (0.0031, 0.0123), "TRI": (0.0123, 0.0231), "SFCW": (6.1e-4 + 1.1e-4, 99 * 2e-4 + 1.3e-4)}


def _key(w):
    return {id(CW): "CW", id(SAW): "SAW", id(TRI): "TRI", id(SFCW): "SFCW"}[id(w)]


def _eirp(chain):
    return chain.budget().eirp


def _a_exact(chain, R, s, g):
    """sqrt(2 Q_b) from rationals of the inputs (EIRP of Stage 2 taken as an exact input)."""
    q = F(2) * F(_eirp(chain)) * F(abs(g)) ** 2 * F(s) / (F((4 * math.pi) ** 2) * F(R) ** 4)
    return math.sqrt(float(q))


def _L_exact(w, t, R, g, model, reduce=False, c=C0):
    """Exact lag psi - arg(Gamma) [rad]. reduce=True: cycles reduced modulo 1 in rationals before the
    multiplication by 2 pi (oracle error ~ 4 eps instead of 2 eps |L|; valid wherever only exp(-j L) is used).
    c: propagation speed (argument added in the 3.4 resolution, default unchanged)."""
    tau = 2 * F(R) / F(c)
    tF = F(t)
    cyc = M3._cyc(w, tF, model) - M3._cyc(w, tF - tau, model)
    if reduce:
        cyc = cyc - math.floor(cyc)
    return TWO_PI * float(cyc) - cmath.phase(complex(g))


def _z_exact(chain, targets, t, model, c=C0):
    """Exact z; independent of phi0 and of the TX insertion phase (they cancel exactly in every lag)."""
    w = chain.waveform
    return sum(_a_exact(chain, p.range_m, s, p.reflection) * cmath.exp(-1j * _L_exact(w, t, p.range_m, p.reflection, model, reduce=True, c=c))
               for p, s in targets)


def _scene(w, targets=THREE):
    return mt.StationaryScene(M3._chain(w), targets)


# --------------------------------------------------------------------------- K1
@pytest.mark.parametrize("w", [CW, SAW, TRI, SFCW])
def test_k1_zero_targets(w):
    """K1: an empty scene gives z = 0, all powers 0, nothing uncertain, error bound 0."""
    s = _scene(w, [])
    t = np.array([0.0, 0.0031, 0.02, 1.0e5 + 0.0123])
    z = s.phasor(t)
    assert z.dtype == complex and z.shape == t.shape and np.all(z == 0)
    assert np.all(s.coherent_power_density(t) == 0) and np.all(s.interference_term(t) == 0)
    assert s.incoherent_power_density == 0.0 and s.max_coherent_power_density == 0.0 and s.n_targets == 0
    assert not np.any(s.uncertain(t)) and np.all(s.error_bound(t) == 0)
    assert np.isnan(s.phasor(np.nan)) and s.phase_lags(t).shape == (0, 4)


# --------------------------------------------------------------------------- K2
@pytest.mark.parametrize("w,model", WAVES)
def test_k2_one_target_equals_increments_3_1_to_3_3(w, model):
    """K2: one target: |z|^2/2 = 3.2 Q_b; z = a exp(-j L) with L the 3.3 phase_lag at velocity 0 (bitwise); at small t
    the physical wave Re{z exp(j phi_TX)} equals the 3.2 echo_wave."""
    g, s_ref, R = 0.6 * cmath.exp(0.4j), 2.5, 1.5
    c = M3._chain(w)
    sc = mt.StationaryScene(c, [(P(R, g), s_ref)])
    re = rq.RadarEquation(c, P(R, g), s_ref)
    e3 = mv.MovingEcho(c, mv.MovingPointTarget(R, 0.0, g))
    t = np.array(X_IN[_key(w)]) + np.array([0.0, 0.5])
    kw = {"model": model}
    a = sc.amplitudes[0]
    assert a == re.wave_amplitude_at_radar and sc.power_densities[0] == re.power_density_at_radar
    z = sc.phasor(t, **kw)
    assert np.array_equal(z, a * np.exp(-1j * e3.phase_lag(t, **kw)))
    assert np.max(np.abs(sc.coherent_power_density(t, **kw) / re.power_density_at_radar - 1.0)) <= 64 * EPS
    assert sc.incoherent_power_density == re.power_density_at_radar
    if w is CW:
        L = 4 * math.pi * R * w.f0 / C0 - cmath.phase(g)
        assert np.max(np.abs(sc.phase_lags(t)[0] - L)) <= 4 * EPS * TWO_PI * w.f0 * 2 * R / C0 + 8 * EPS * abs(L)
    wave = np.real(z * np.exp(1j * c.transmitter.phase(t, **kw)))
    assert np.max(np.abs(wave - re.echo_wave(t, strict=False, **kw))) <= a * 3e-6


# --------------------------------------------------------------------------- K3
@pytest.mark.parametrize("w,model", [(SAW, "vco"), (SFCW, "coherent"), (CW, "vco")])
def test_k3_order_of_targets_does_not_matter(w, model):
    """K3: every permutation of three targets gives bitwise-identical results."""
    t = np.array(X_IN[_key(w)]) + np.array([0.0, 1.0e4])
    ref = None
    for perm in itertools.permutations(THREE):
        s = _scene(w, list(perm))
        out = (s.phasor(t, model=model), s.interference_term(t, model=model), s.uncertain(t),
               s.error_bound(t, model=model), s.amplitudes, s.targets)
        if ref is None:
            ref = out
            continue
        for a_, b_ in zip(out[:5], ref[:5]):
            assert np.array_equal(a_, b_)
        assert out[5] == ref[5]


# --------------------------------------------------------------------------- K4
def test_k4_linearity_in_gamma_and_equal_targets():
    """K4: co-located targets (same R and sigma_ref) add as their reflections add; two equal targets give 4 Q_1."""
    g1, g2 = 0.6 * cmath.exp(0.4j), 0.3 * cmath.exp(-1.1j)
    for w, model in WAVES:
        t = np.array(X_IN[_key(w)]) + 1.0e5
        two = _scene(w, [(P(1.5, g1), 2.5), (P(1.5, g2), 2.5)])
        one = _scene(w, [(P(1.5, g1 + g2), 2.5)])
        tol = two.error_bound(t, model=model) + one.error_bound(t, model=model)
        assert np.all(np.abs(two.phasor(t, model=model) - one.phasor(t, model=model)) <= tol)
        eq = _scene(w, [(P(1.5, 1.0), 1.0), (P(1.5, 1.0), 1.0)])
        q1 = eq.power_densities[0]
        assert np.max(np.abs(eq.coherent_power_density(t, model=model) / (4 * q1) - 1.0)) <= 16 * EPS
        assert eq.incoherent_power_density == 2 * q1


# --------------------------------------------------------------------------- K5
@pytest.mark.parametrize("w,model", WAVES)
def test_k5_opposite_reflections_cancel_to_the_error_bound(w, model):
    """K5: Gamma_2 = -Gamma_1 at the same range: |z| at the error-bound level, Q_coh >= 0, interference = -Q_inc."""
    g = 0.6 * cmath.exp(0.4j)
    s = _scene(w, [(P(1.5, g), 2.5), (P(1.5, -g), 2.5)])
    for t0 in (0.0, 1.0e5):
        t = np.array(X_IN[_key(w)]) + t0
        z, b = s.phasor(t, model=model), s.error_bound(t, model=model)
        assert np.all(np.abs(z) <= b)
        q = s.coherent_power_density(t, model=model)
        assert np.all(q >= 0.0) and np.all(q <= 0.5 * b * b)
        A = float(np.sum(s.amplitudes))
        assert np.all(np.abs(s.interference_term(t, model=model) + s.incoherent_power_density) <= 16 * EPS * A * A + A * b)


# --------------------------------------------------------------------------- K6
def test_k6_unequal_amplitudes_extremes_and_phase_average():
    """K6: a_2 = a_1/2: Q_coh between 0.25 Q_1 and 2.25 Q_1; the mean over N equally spaced arg(Gamma_2) is Q_inc."""
    t = np.array([0.0031, 0.0123, 1.0e5])
    base = _scene(CW, [(P(1.5, 1.0), 1.0)])
    q1 = base.power_densities[0]
    assert abs(q1 - 1.796999e-3) < 5e-10 and abs(base.amplitudes[0] - 5.994996e-2) < 5e-9
    for th, factor in ((0.0, 2.25), (math.pi, 0.25)):
        s = _scene(CW, [(P(1.5, 1.0), 1.0), (P(1.5, cmath.exp(1j * th)), 0.25)])
        A, b = float(np.sum(s.amplitudes)), float(np.max(s.error_bound(t)))
        assert np.all(np.abs(s.coherent_power_density(t) - factor * q1) <= A * b + 64 * EPS * q1)
    assert abs(2.25 * q1 - 4.043247e-3) < 5e-10 and abs(0.25 * q1 - 4.492496e-4) < 5e-11
    for N in (3, 4, 7):
        qs = []
        for k in range(N):
            s = _scene(CW, [(P(1.5, 1.0), 1.0), (P(1.5, cmath.exp(2j * math.pi * k / N)), 0.25)])
            qs.append(s.coherent_power_density(t))
            A, b = float(np.sum(s.amplitudes)), float(np.max(s.error_bound(t)))
        assert np.all(np.abs(np.mean(qs, axis=0) - 1.25 * q1) <= A * b + 64 * N * EPS * q1)
        assert abs(s.incoherent_power_density - 1.25 * q1) <= 8 * EPS * q1


# --------------------------------------------------------------------------- K7
def test_k7_cw_two_ranges_and_richards_2_51():
    """K7: CW two ranges against exact rationals; period lambda/2 at constant amplitudes; quarter-wave null;
    Richards eq. (2.51) relative cross section from amplitudes normalised by R_i^2."""
    lam = C0 / CW.f0
    c = M3._chain(CW)
    t = np.array([0.0031, 1.0e6])
    g2 = 0.8 * cmath.exp(0.3j)
    for dR in (0.01, 0.0349, 0.05, 0.1, 0.3):
        tg_ = [(P(1.5, 1.0), 1.0), (P(1.5 + dR, g2), 1.0)]
        s = mt.StationaryScene(c, tg_)
        b = s.error_bound(t)
        for i, ti in enumerate(t):
            assert abs(s.phasor(ti) - _z_exact(c, tg_, float(ti), "vco")) <= b[i]
        a1, a2 = s.amplitudes
        dL = 4 * math.pi * (1.5 - (1.5 + dR)) / lam - (0.0 - 0.3)
        assert np.all(np.abs(s.coherent_power_density(t) - (0.5 * a1 * a1 + 0.5 * a2 * a2 + a1 * a2 * math.cos(dL)))
                      <= (a1 + a2) * b + 1e-12 * (a1 + a2) ** 2)
    # period lambda / 2 with sigma_2 scaled to keep a_2 constant
    qa, qb = [], []
    for dR in (0.02, 0.02 + lam / 2):
        R2 = 1.5 + dR
        s = mt.StationaryScene(c, [(P(1.5, 1.0), 1.0), (P(R2, g2), (R2 / 1.5) ** 4)])
        (qa if dR == 0.02 else qb).append(float(s.coherent_power_density(0.0031)))
    assert abs(qa[0] - qb[0]) <= 1e-9 * qa[0]
    # quarter wave: destructive
    R2 = 1.5 + lam / 4
    s = mt.StationaryScene(c, [(P(1.5, 1.0), 1.0), (P(R2, 1.0), (R2 / 1.5) ** 4)])
    a = s.amplitudes[0]
    assert abs(s.phasor(0.0031)) <= float(s.error_bound(0.0031)) + a * (4 * math.pi / lam * EPS * (1.5 + R2) + 16 * EPS)
    assert abs((R2 / 1.5) ** 4 - 1.096366) < 1e-6
    # Richards (2.51)
    rng = np.random.default_rng(7)
    Rs, sig = 1.5 + 0.1 * rng.random(5), 0.5 + rng.random(5)
    s = mt.StationaryScene(c, [(P(float(R), 1.0), float(q)) for R, q in zip(Rs, sig)])
    k = math.sqrt(2.0 * _eirp(c) / (4 * math.pi) ** 2)
    Rc = np.array([p.range_m for p, _ in s.targets])
    zeta = np.sum(s.amplitudes * Rc ** 2 / k * np.exp(-1j * s.phase_lags(0.0031)))
    ref = np.sum(np.sqrt(sig) * np.exp(-1j * 4 * np.pi * Rs / lam))
    assert abs(abs(zeta) ** 2 - abs(ref) ** 2) <= 1e-11 * np.sum(np.sqrt(sig)) ** 2


# --------------------------------------------------------------------------- K8
def test_k8_sawtooth_interference_turns_at_s_delta_tau():
    """K8: 1.5 m and 1.8 m inside one ramp: interference a1 a2 cos(dL(x)), dL linear at 2 pi S dtau (50.535 Hz);
    sampled mean over n dyadic instants equals the exact discrete (Dirichlet) sum."""
    s = _scene(SAW, [(P(1.5, 1.0), 1.0), (P(1.8, 1.0), 1.0)])
    a1, a2 = s.amplitudes
    S = SAW.cfg.B / SAW.cfg.Tc
    tau1, tau2 = 2 * 1.5 / C0, 2 * 1.8 / C0
    assert abs(S * (tau2 - tau1) - 50.535) < 1e-3
    h, x0, n = 2.0 ** -16, 2.0 ** -10, 1000
    x = x0 + h * np.arange(n)
    dL = lambda xx: TWO_PI * ((SAW.cfg.f0 + S * xx) * (tau1 - tau2) - 0.5 * S * (tau1 ** 2 - tau2 ** 2))
    alpha, beta = dL(x0), TWO_PI * S * (tau1 - tau2) * h
    mean_exact = a1 * a2 * math.sin(n * beta / 2) / (n * math.sin(beta / 2)) * math.cos(alpha + (n - 1) * beta / 2)
    it = s.interference_term(x)
    b = s.error_bound(x)
    assert abs(np.mean(it) - mean_exact) <= (a1 + a2) * float(np.max(b)) + 1e-9 * a1 * a2
    for i in (0, 357, 999):
        exact = a1 * a2 * math.cos(_L_exact(SAW, float(x[i]), 1.5, 1.0, "vco") - _L_exact(SAW, float(x[i]), 1.8, 1.0, "vco"))
        assert abs(it[i] - exact) <= (a1 + a2) * b[i]


# --------------------------------------------------------------------------- K9
@pytest.mark.parametrize("w,model", WAVES)
def test_k9_precision_against_exact_rationals_up_to_1e6_s(w, model):
    """K9: |z - z_exact| <= error_bound for three targets at offsets up to 1e6 s. Pre-registered: "the bound is
    independent of |t| inside ramps and dwells (<= 3e-6 sum a)" -- FALSE as stated (record 6.1, 6.7, review T-05):
    the instant term grows with |t| (+64 % for the sawtooth at 1e6 s); the derived threshold below includes it."""
    c = M3._chain(w)
    s = mt.StationaryScene(c, THREE)
    A = float(np.sum(s.amplitudes))
    for t0 in (0.0, 1.0, 1.0e2, 1.0e4, 1.0e5, 1.0e6):
        if w is not CW:
            t0 = math.floor(t0 / w.T_rep) * w.T_rep
        for x in X_IN[_key(w)]:
            t = t0 + x
            z, b = complex(s.phasor(t, model=model)), float(s.error_bound(t, model=model))
            assert not math.isnan(b)
            assert abs(z - _z_exact(c, THREE, t, model)) <= b, (t0, x, abs(z - _z_exact(c, THREE, t, model)), b)
            # First run (record 6.1): the literal 3e-6 of prediction K9 was WRONG for the triangle (T_rep = 40 ms, so
            # the arithmetic term 16 eps 2 pi f_max T_rep is 2.4e-6, not 1.2e-6; obtained 3.68e-7 > 3.54e-7 for
            # sum a = 0.118). Replaced by the derived size: arithmetic term + instant term with the largest offset
            # S tau_max of an echo inside a ramp (0 inside an SFCW dwell) + (72 + N) eps; the accuracy assertion above
            # is unchanged.
            if w is CW:
                thr = 1e-12
            else:
                tau_max = 2 * 2.31 / C0
                off_max = 0.0 if w is SFCW else w.bandwidth / w.cfg.Tc * tau_max
                thr = 16 * EPS * TWO_PI * w.f_max * (w.T_rep + tau_max) + TWO_PI * off_max * 2 * EPS * t + 80 * EPS
            assert b <= thr * A * (1 + 1e-9)


def test_k9b_absolute_phase_route_loses_the_lag_s02_contrast():
    """K9 (contrast, documents S-02 of 3.3): the 3.1 absolute-instant lag (what superposing the 3.2 echo_wave of
    each target would use) is wrong by > 1e-3 rad at 1e5 s, while the scene's lag is inside its bound."""
    c = M3._chain(SAW)
    worst = 0.0
    for x in (0.0031, 0.0077, 0.0123, 0.0189):
        t = 5_000_000 * SAW.T_rep + x
        L_ex = _L_exact(SAW, t, 1.5, 1.0, "vco")
        L_31 = float(tg.Echo(c, P(1.5, 1.0)).phase_lag(t))
        worst = max(worst, abs(L_31 - L_ex))
        s = _scene(SAW, [(P(1.5, 1.0), 1.0)])
        assert abs(float(s.phase_lags(t)[0]) - L_ex) <= float(s.error_bound(t)) / s.amplitudes[0]
    assert worst > 1e-3


# --------------------------------------------------------------------------- K10
def test_k10_uncertainty_mask():
    """K10: CW never uncertain; the S-01 instants of review 3.3 (first float after b + tau at 1e4 s) and instants on
    boundaries are flagged; random instants near 1 s are not; flagged outputs are NaN unless exclude_uncertain=False."""
    cw = _scene(CW)
    assert not np.any(cw.uncertain(np.array([0.0, 1e-9, 1e6, 123456.789])))
    s = _scene(SAW, [(P(1.5, 1.0), 1.0)])
    Tr, tau = F(SAW.T_rep), 2 * F(1.5) / F(C0)
    n0 = math.floor(F(1.0e4) / Tr)
    ts = np.array([M3._first_float_after((n0 + m) * Tr + tau) for m in range(200)])
    assert np.all(s.uncertain(ts))
    assert np.all(np.isnan(s.phasor(ts))) and np.all(np.isfinite(s.phasor(ts, exclude_uncertain=False)))
    assert np.all(np.isnan(s.coherent_power_density(ts))) and np.all(np.isnan(s.error_bound(ts)))
    on = np.array([0.0, SAW.T_rep, 7 * SAW.T_rep, 1.0e4, SAW.cfg.Tc])
    assert np.all(s.uncertain(on))
    sf = _scene(SFCW, [(P(1.5, 1.0), 1.0)])
    Ts = F(SFCW.T_step)
    k0 = math.floor(F(1.0e4) / Ts)
    tsf = np.array([M3._first_float_after((k0 + m) * Ts + tau) for m in range(50)])
    assert np.all(sf.uncertain(tsf))
    rng = np.random.default_rng(3)
    tr = 1.0 + 0.02 * rng.random(100_000)
    tr = tr[np.abs(tr - 1.0) > 1e-9]
    assert not np.any(_scene(SAW).uncertain(tr)) and not np.any(_scene(SFCW).uncertain(tr))


# --------------------------------------------------------------------------- K11, K12
@pytest.mark.parametrize("w,model", WAVES)
def test_k11_k12_bounds_and_identity(w, model):
    """K11: 0 <= Q_coh <= (sum a)^2/2 <= N Q_inc. K12: Q_coh - Q_inc = interference term."""
    s = _scene(w)
    t = 0.000123 + np.linspace(0.0, 0.06, 2001) + 1.0e4
    q = s.coherent_power_density(t, model=model)
    ok = np.isfinite(q)
    assert np.count_nonzero(ok) > 1990
    q = q[ok]
    A = float(np.sum(s.amplitudes))
    assert np.all(q >= 0.0) and np.all(q <= s.max_coherent_power_density * (1 + 8 * EPS))
    assert s.max_coherent_power_density <= 3 * s.incoherent_power_density * (1 + 8 * EPS)
    it = s.interference_term(t, model=model)[ok]
    assert np.max(np.abs(q - s.incoherent_power_density - it)) <= 16 * EPS * A * A


# --------------------------------------------------------------------------- K13
def test_k13_domain():
    """K13: refusals; Gamma = 0 contributes nothing and is not masked; keywords pass; non-finite instants."""
    c = M3._chain(SAW)
    with pytest.raises(TypeError, match="3.5"):
        mt.StationaryScene(c, [(mv.MovingPointTarget(1.5, 0.0), 1.0)])
    with pytest.raises(TypeError):
        mt.StationaryScene(c, [P(1.5, 1.0)])
    with pytest.raises(TypeError):
        mt.StationaryScene(c, [("x", 1.0)])
    with pytest.raises(TypeError):
        mt.StationaryScene(c.transmitter, [])
    with pytest.raises(ValueError):
        mt.StationaryScene(c, [(P(0.0, 1.0), 1.0)])
    with pytest.raises(ValueError):
        mt.StationaryScene(c, [(P(1.5, 1.0), -1.0)])
    base = mt.StationaryScene(c, THREE)
    zero = mt.StationaryScene(c, THREE + [(P(1.7, 0.0), 1.0), (P(1.55, 1.0), 0.0)])
    t = np.array([0.0031, 0.0123, 1.0e5 + 0.0031])
    assert np.array_equal(base.phasor(t), zero.phasor(t))
    assert np.count_nonzero(zero.amplitudes == 0.0) == 2
    n0 = math.floor(F(1.0e4) / F(SAW.T_rep))
    tz = M3._first_float_after(n0 * F(SAW.T_rep) + 2 * F(1.7) / F(C0))
    assert zero.uncertain(tz) == base.uncertain(tz)
    with pytest.raises(ValueError):
        base.phasor(t, model="nonsense")
    zp = base.phasor(t, phi0=1.3)
    assert np.all(np.abs(zp - base.phasor(t)) <= 2 * base.error_bound(t))
    bad = np.array([np.nan, np.inf, -np.inf])
    assert np.all(np.isnan(base.phasor(bad))) and np.all(np.isnan(base.coherent_power_density(bad)))
    assert np.all(np.isnan(base.interference_term(bad))) and np.all(np.isnan(base.error_bound(bad)))
    assert not np.any(base.uncertain(bad))
    dup = mt.StationaryScene(c, [THREE[0], THREE[0]])
    assert dup.n_targets == 2


# --------------------------------------------------------------------------- K14
@pytest.mark.parametrize("w,model", WAVES)
def test_k14_integration_generator_tx_chain_scene(w, model):
    """K14: Generator -> TX chain -> scene: finite outputs at non-flagged instants; Stage 2 budget unchanged; one
    target equals the 3.2 RadarEquation."""
    c = M3._chain(w)
    before = c.budget()
    s = mt.StationaryScene(c, THREE)
    t = 0.000777 + np.linspace(0.0, 3 * (0.02 if w is CW else w.T_rep), 3001)
    z = s.phasor(t, model=model)
    ok = ~s.uncertain(t)
    assert np.all(np.isfinite(z[ok])) and np.all(np.isnan(z[~ok]))
    after = c.budget()
    assert after.eirp == before.eirp and after.P_rad == before.P_rad
    for (p, sr), q in zip(s.targets, s.power_densities):
        assert q == rq.RadarEquation(c, p, sr).power_density_at_radar


# --------------------------------------------------------------------------- added after the first mutation run (record 6.4)
def test_k15_mask_width_follows_the_stage1_snap_and_all_boundaries():
    """Survivors M1, M2, M6, I4. Review 3.3 S-03: Stage 1 moves an instant within 16 eps max(|t|, T) of a boundary
    onto it, and in the first tau the lag then errs by up to 2 pi B 16 eps |t|, which the bound does not cover; so
    instants 9-15 eps |t| after a reception boundary must be flagged. The triangle apex and the sawtooth idle
    boundary (T_c) are boundaries too. The interference term is masked like the phasor."""
    for w in (SAW, TRI, M3.SAW_IDLE, SFCW):
        s = _scene(w, [(P(1.5, 1.0), 1.0)])
        Tb = F(w.T_step) if w is SFCW else F(w.T_rep)
        t0 = 1.0e6
        n0 = math.floor(F(t0) / Tb)
        bset = [F(0)] if w in (SAW, SFCW) else [F(0), F(w.cfg.Tc)]
        for m in range(5):
            for b in bset:
                cross = (n0 + m) * Tb + b
                for k in (9.0, 12.0, 15.0):
                    t = M3._first_float_after(cross + F(k * EPS * t0))
                    assert bool(s.uncertain(t)), (w, m, b, k)
                    assert np.isnan(s.interference_term(t)) and np.isnan(s.phasor(t))


def test_k16_error_bound_is_the_documented_formula():
    """Survivors B1, B2, B4, B5: error_bound equals sum_i a_i (b_i + (72 + N) eps) with the b_i of record 4.1,
    recomputed here from the definition (the measured errors are only a few % of it, so a smaller bound would
    pass the accuracy tests; the documented bound is what this assertion pins)."""
    for w, model in WAVES:
        s = _scene(w)
        N = s.n_targets
        xs = list(X_IN[_key(w)]) + ([] if w is CW else [4.0e-9])          # 4 ns: first tau after a boundary
        if w is SFCW:
            xs.append(7 * 2e-4 + 5.0e-9)                                   # first tau of a dwell: cross-step
        for t0 in (0.0, 1.0e5):
            if w is not CW:
                t0 = math.floor(t0 / w.T_rep) * w.T_rep
            for x in xs:
                t = t0 + x
                if bool(s.uncertain(t)):
                    continue
                exp_ = 0.0
                for (p, sr), a in zip(s.targets, s.amplitudes):
                    tau = 2 * p.range_m / C0
                    if w is CW:
                        b = 4 * EPS * TWO_PI * w.f0 * tau
                    else:
                        off = abs(float(mv.MovingEcho(M3._chain(w), mv.MovingPointTarget(p.range_m, 0.0)).frequency_offset(t)))
                        b = 16 * EPS * TWO_PI * w.f_max * (w.T_rep + tau) + TWO_PI * off * 2 * EPS * abs(t)
                        b += M3._delta_b(w, t, tau)                         # review 3.6 R-01 (record 3.6c)
                        if w is SFCW and model == "coherent" and off > 0:
                            b += 8 * EPS * TWO_PI * w.bandwidth * abs(t)
                    # resolution 3.4 T-01: + 4 eps (|phi0| + |theta|), theta = 0.7 rad in the EXAMPLE TX config
                    exp_ += a * (b + 4 * EPS * (0.0 + abs(M3.TXC.phase_rad)) + (72 + N) * EPS)
                assert math.isclose(float(s.error_bound(t, model=model)), exp_, rel_tol=1e-12), (w, model, t)


def test_k17_scaled_speed_and_pair_structure():
    """Survivors C3, C7: the scene's c reaches the phase (scaled c = 343 m/s, CW: L = 2 pi f0 2R/c exactly in
    form); a target entry must be a 2-tuple. (C6, the c given to the 3.2 RadarEquation, is EQUIVALENT: Q_b does not
    depend on c.)"""
    s = mt.StationaryScene(M3._chain(CW), [(P(1.5, 1.0), 1.0)], c=343.0)
    L = float(s.phase_lags(0.0031)[0])
    assert abs(L - TWO_PI * CW.f0 * 2 * 1.5 / 343.0) <= 8 * EPS * abs(L)
    assert s.c == 343.0
    with pytest.raises(TypeError):
        mt.StationaryScene(M3._chain(CW), [(P(1.5, 1.0), 1.0, 0.0)])
    with pytest.raises(TypeError):
        mt.StationaryScene(M3._chain(CW), [[P(1.5, 1.0), 1.0]])


def test_k18_echo_snap_zone_at_small_times():
    """Survivors M1, M2 (found after the first mutation run, record 6.4): Stage 1 also moves the DELAYED local
    instant x - tau onto a boundary when it is within 16 eps max(|x - tau|, T) of it (about 7e-17 s), at any |t|.
    For the sawtooth 'reset' convention an instant 5e-17 s before b + tau (echo truly still in the previous ramp)
    then returns the lag of the new ramp: wrong by about 3e8 rad, at t of the order of 1e-8 s already (the chirp
    analogue of review 3.3 S-05). The mask must flag these instants (margin 2 * 16 eps (T_rep + tau_max))."""
    s = _scene(SAW, [(P(1.5, 1.0), 1.0)])
    tau = 2 * F(1.5) / F(C0)
    for n in (0, 1, 3):
        t = float(n * F(SAW.T_rep) + tau - F(5e-17))
        d = float(n * F(SAW.T_rep) + tau - F(t))
        assert 3.6e-17 < d < 7.0e-17
        L = float(s.phase_lags(t, exclude_uncertain=False, model="reset")[0])   # (resolution T-04: masked by default)
        assert abs(L - _L_exact(SAW, t, 1.5, 1.0, "reset")) > 1e6               # documented: wrong side (UNWRAPPED lag;
        # resolution T-02: the jump is 1e-9 cycles here, so z itself is only ~8e-7 a off; see K20 for a real z error)
        assert np.isnan(s.phase_lags(t, model="reset")[0])
        assert bool(s.uncertain(t)) and np.isnan(s.phasor(t, model="reset"))


# ---------------------------------------------------------------- resolution of review 3.4 (added after the review)
from fmcwsim import transmitter as tx                     # noqa: E402
from fmcwsim import tx_chain as ch                        # noqa: E402
from fmcwsim import waveform as wf                        # noqa: E402

# Non-whole-cycle waveforms (review T-02): the phase jumps at the boundaries are NOT whole cycles, so an instant
# classified on the wrong side gives a wrong z, not only a wrong unwrapped lag.
SAW_NI = wf.SawtoothFMCW(2.1475e9, 505e6, 20.0000001e-3)                     # 'reset' jump: 0.24 cycles
SFCW_NI = wf.SteppedFrequencyWaveform(2.1475e9, 5.05e6, 100, 0.2003e-3)     # 'reset' step jumps: 0.25, 0.765 cycles


def _chain_tx(w, theta):
    return ch.TransmitChain(w, tx.TxConfig(gain_db=M3.TXC.gain_db, phase_rad=theta, R_load=M3.TXC.R_load), M3.ANT,
                            A_in=M3.A_IN)


def test_k19_phase_offsets_phi0_and_theta_are_in_the_bound():
    """Review T-01: phi0 and the TX insertion phase theta cancel in the lag but are rounded first; the bound now
    contains 4 eps (|phi0| + |theta|). Before the resolution CW gave error/bound = 130 at phi0 = 1e6 rad."""
    for w, x in ((CW, 0.0031), (SAW, 0.0123), (SFCW, 99 * 2e-4 + 1.3e-4)):
        model = "continuous" if w is SFCW else "vco"
        for theta, phi0 in ((0.7, 1.0e6), (0.7, 1.0e9), (0.7, 1.0e12), (1.0e9, 0.0), (1.0e12, 3.0)):
            c = _chain_tx(w, theta)
            s = mt.StationaryScene(c, THREE)
            for t in (x, 1.0e4 + x if w is CW else math.floor(1.0e4 / w.T_rep) * w.T_rep + x):
                z, b = complex(s.phasor(t, model=model, phi0=phi0)), float(s.error_bound(t, model=model, phi0=phi0))
                assert abs(z - _z_exact(c, THREE, t, model)) <= b, (w, theta, phi0, t)
                b0 = float(s.error_bound(t, model=model))
                assert math.isclose(b - b0, float(np.sum(s.amplitudes)) * 4 * EPS * abs(phi0), rel_tol=1e-6, abs_tol=8 * EPS * b0)


def test_k20_mask_is_needed_for_z_itself_non_whole_cycle_waveforms():
    """Review T-02: with non-whole-cycle jumps the masked instants are really wrong in z (|z - z_exact| > bound with
    exclude_uncertain=False), every such instant is flagged, and the default output there is NaN."""
    c = M3._chain(SAW_NI)
    s = mt.StationaryScene(c, [(P(1.5, 1.0), 1.0)])
    tau = 2 * F(1.5) / F(C0)
    for n in (0, 1, 3):                                   # echo snap zone (the K18 instants)
        t = float(n * F(SAW_NI.T_rep) + tau - F(5e-17))
        z = complex(s.phasor(t, exclude_uncertain=False, model="reset"))
        assert abs(z - _z_exact(c, s.targets, t, "reset")) > 1e3 * float(s.error_bound(t + 1e-6, model="reset"))
        assert bool(s.uncertain(t)) and np.isnan(s.phasor(t, model="reset"))
    for w, model in ((SAW_NI, "reset"), (SFCW_NI, "reset")):   # review 3.3 S-01 instants at 1e4 s
        c = M3._chain(w)
        s = mt.StationaryScene(c, [(P(1.5, 1.0), 1.0)])
        Tb = F(w.T_step) if w is SFCW_NI else F(w.T_rep)
        n0 = math.floor(F(1.0e4) / Tb)
        wrong = 0
        for m in range(300):
            t = M3._first_float_after((n0 + m) * Tb + tau)
            b_out = float(s.error_bound(t + 1e-6, model=model))     # bound of a nearby unmasked instant
            if abs(complex(s.phasor(t, exclude_uncertain=False, model=model)) - _z_exact(c, s.targets, t, model)) > b_out:
                wrong += 1
                assert bool(s.uncertain(t)), (w, m)
        assert wrong > 0, w


def test_k21_mask_with_tau_beyond_t_rep_and_non_vacuum_speed():
    """Review T-03 (survivors R1, R3, R12): (a) the margin floor T_rep + tau_max matters when tau > T_rep
    (c = 343 m/s, R = 12 m, tau = 70 ms); (b) the mask uses the scene's c; both on the non-whole-cycle sawtooth;
    (c) K3 with co-located targets of equal sigma_ref (order decided by Gamma)."""
    c = M3._chain(SAW_NI)
    s = mt.StationaryScene(c, [(P(12.0, 1.0), 1.0)], c=343.0)
    tauF, Tr = 2 * F(12.0) / F(343.0), F(SAW_NI.T_rep)
    assert float(tauF) > float(Tr)
    for d in (0.70, 0.80, 0.90):
        for n in (0, 1, 3):
            t = float(n * Tr + tauF - 3 * Tr - F(d * EPS))
            assert bool(s.uncertain(t)), (d, n)
            err = abs(complex(s.phasor(t, exclude_uncertain=False, model="reset")) - _z_exact(c, s.targets, t, "reset", c=343.0))
            assert err > float(s.error_bound(t + 1e-6, model="reset"))
    s = mt.StationaryScene(c, [(P(1.5, 1.0), 1.0)], c=343.0)
    tauF = 2 * F(1.5) / F(343.0)
    n0 = math.floor(F(1.0e4) / Tr)
    ts = np.array([M3._first_float_after((n0 + m) * Tr + tauF) for m in range(200)])
    assert np.all(s.uncertain(ts))
    errs = [abs(complex(s.phasor(t, exclude_uncertain=False, model="reset")) - _z_exact(c, s.targets, t, "reset", c=343.0)) for t in ts]
    assert max(errs) > float(s.error_bound(ts[0] + 1e-6, model="reset"))
    co = [(P(1.5, 0.6 * cmath.exp(0.4j)), 1.0), (P(1.5, 0.6 * cmath.exp(-0.4j)), 1.0), (P(1.5, 0.3), 1.0)]
    t = np.array([0.0031, 0.0123])
    ref = None
    for perm in itertools.permutations(co):
        sc = _scene(SAW, list(perm))
        out = (sc.phasor(t), sc.interference_term(t), sc.phase_lags(t))
        if ref is None:
            ref = out
        assert all(np.array_equal(a_, b_) for a_, b_ in zip(out, ref))


@pytest.mark.parametrize("w,model", WAVES[1:])
def test_k22_accuracy_just_outside_the_mask_at_large_times(w, model):
    """Review T-13: instants at 1.5, 3 and 8 mask widths after every boundary b and every echo crossing b + tau_i
    (first tau after a boundary, SFCW cross-step) at 1e5 s, three targets: within the bound where not masked."""
    c = M3._chain(w)
    s = mt.StationaryScene(c, THREE)
    Tb = F(w.T_step) if w is SFCW else F(w.T_rep)
    bs = [F(0)] if w is SFCW else [F(0), F(w.cfg.Tc)]
    n0 = math.floor(F(1.0e5) / Tb)
    tau_max = max(2 * p.range_m / C0 for p, _ in THREE)
    checked = 0
    for r in (0, 1):
        for b in bs:
            for shift in [F(0)] + [2 * F(p.range_m) / F(C0) for p, _ in THREE]:
                cross = (n0 + r) * Tb + b + shift
                m = 2 * (16 * EPS * max(float(cross), float(w.T_rep) + tau_max) + EPS * float(cross))
                for k in (1.5, 3.0, 8.0):
                    t = float(cross + F(k * m))
                    if bool(s.uncertain(t)):                     # may sit near ANOTHER crossing
                        continue
                    checked += 1
                    assert abs(complex(s.phasor(t, model=model)) - _z_exact(c, THREE, t, model)) <= float(
                        s.error_bound(t, model=model)), (r, b, shift, k)
    assert checked >= 20


# ------------------------------------------- added in the 3.4 verification resolution (V-01, V-02, V-03), 2026-11-12
def test_k23_mask_factor_two_is_needed_first_repetition():
    """Verification V-01 (candidate test v5_r2_kill_test.py, adopted unchanged): in the first repetition the slack of
    a factor-1 margin over the Stage 1 echo snap tolerance 16 eps T_rep is only 16 eps tau + eps |t| (~4e-23 s), below
    the rounding of the scene's boundary distance (~ulp(T_rep / 2) / 2). These instants are snapped by Stage 1 (echo
    put in the new ramp, 'reset' jump not whole cycles), so z is wrong by ~2 a; the factor-2 mask must flag them."""
    for w, t in ((wf.TriangleFMCW(2.1475e9, 505e6, 20.0000001e-3), 1.0006922715430472e-08),
                 (wf.SawtoothFMCW(2.1475e9, 505e6, 11.1111111e-3), 1.000692281647944e-08)):
        c = M3._chain(w)
        s = mt.StationaryScene(c, [(P(1.5, 1.0), 1.0)])
        assert bool(s.uncertain(t)) and np.isnan(s.phasor(t, model="reset"))
        err = abs(complex(s.phasor(t, exclude_uncertain=False, model="reset")) - _z_exact(c, s.targets, t, "reset"))
        assert err > 1e3 * float(s.error_bound(t + 1e-6, model="reset"))


def test_k24_exclude_uncertain_keyword_only_and_phi0_checked():
    """Verification V-02/V-03: a positional second argument (e.g. a model string) is refused instead of being read
    as exclude_uncertain; error_bound applies the Stage 1 phi0 rules (P1-P3) like the generator."""
    s = mt.StationaryScene(M3._chain(SAW), [(P(1.5, 1.0), 1.0)])
    for f in (s.phase_lags, s.phasor, s.coherent_power_density, s.interference_term):
        with pytest.raises(TypeError):
            f(0.0031, "reset")
    for bad, exc in ((float("nan"), ValueError), (float("inf"), ValueError), (True, TypeError), ("1.0", TypeError)):
        with pytest.raises(exc):
            s.error_bound(0.0031, phi0=bad)
