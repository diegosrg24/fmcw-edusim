"""E3a test support: INDEPENDENT oracles of the retarded-time problem (no import of fmcwsim.motion_target).

All oracles take the exact binary values of the float inputs (mpmath.mpf(float) is exact) and work at 60 significant
digits inside `mp.workdps(60)` (the global mpmath precision is never changed, so other test files are not affected).
The retarded-time root of the oscillation is found with mpmath.findroot on a bracket by the Illinois method (no Newton,
no shared code with the module under test); the constant-velocity case is exact rational arithmetic. Results are
returned as exact `fractions.Fraction` copies of the 60-digit values, so comparisons in the tests are exact.
The tests at the end check the oracles themselves.
"""
from fractions import Fraction as F

import mpmath as mp

DPS = 60
TOL = mp.mpf(10) ** -52


def _frac(x) -> F:
    """Exact Fraction of an mpf."""
    sign, man, e, _bc = x._mpf_                              # value = (-1)**sign * man * 2**e (mpf.man is the magnitude)
    m, e = (-1) ** int(sign) * int(man), int(e)
    return F(m) * (F(2) ** e) if e >= 0 else F(m, 2 ** (-e))


def osc_state(R_mean, x_r, f_m, phi, t_ref, t, c):
    """Oscillation (module convention) at the exact binary inputs. Returns a dict of Fractions:
    delta (= t - t_r, one-way delay), R_t (R at reception), R_r (R(t_r) = c delta), v_t, v_r, d_t, d_r, a_t, kappa,
    arg_t (mechanical phase at the reception instant, not reduced)."""
    with mp.workdps(DPS):
        Rm, xr, fm, ph, tr, tt, cc = (mp.mpf(v) for v in (R_mean, x_r, f_m, phi, t_ref, t, c))
        w = 2 * mp.pi * fm

        def Fn(d):
            return cc * d - (Rm + xr * mp.sin(w * (tt - tr - d) + ph))

        arg_t = w * (tt - tr) + ph
        Rt = Rm + xr * mp.sin(arg_t)
        vmax = w * xr
        if Rt == 0:
            d = mp.mpf(0)
        else:
            d = mp.findroot(Fn, (mp.mpf(0), Rt / (cc - vmax)), solver="illinois", tol=TOL, maxsteps=500,
                            verify=False)
        assert abs(Fn(d)) < mp.mpf(10) ** -45, "oracle did not converge"
        arg_r = w * (tt - tr - d) + ph
        v_r = w * xr * mp.cos(arg_r)
        out = dict(delta=d, R_t=Rt, R_r=Rm + xr * mp.sin(arg_r), v_t=w * xr * mp.cos(arg_t), v_r=v_r,
                   d_t=xr * mp.sin(arg_t), d_r=xr * mp.sin(arg_r), a_t=-(w ** 2) * xr * mp.sin(arg_t),
                   kappa=(1 - v_r / cc) / (1 + v_r / cc))
        return {k: _frac(v) for k, v in out.items()}


def osc_kappa_by_difference(R_mean, x_r, f_m, phi, t_ref, t, c, h=1e-8):
    """kappa = d t_tx / dt by a Richardson-extrapolated central difference of the 60-digit t_tx(t) (error O(h^4))."""
    with mp.workdps(DPS):
        h = mp.mpf(h)

        def ttx_mp(tv):
            # re-solve at an mpf instant: same equations, mpf input (not restricted to floats)
            Rm, xr, fm, ph, tr, cc = (mp.mpf(v) for v in (R_mean, x_r, f_m, phi, t_ref, c))
            w = 2 * mp.pi * fm

            def Fn(d):
                return cc * d - (Rm + xr * mp.sin(w * (tv - tr - d) + ph))
            Rt = Rm + xr * mp.sin(w * (tv - tr) + ph)
            d = mp.findroot(Fn, (mp.mpf(0), Rt / (cc - w * xr)), solver="illinois", tol=mp.mpf(10) ** -58,
                            maxsteps=800, verify=False)
            return tv - 2 * d

        t0 = mp.mpf(t)

        def D(hh):
            return (ttx_mp(t0 + hh) - ttx_mp(t0 - hh)) / (2 * hh)

        r = (4 * D(h / 2) - D(h)) / 3
        return _frac(r)


def cv_delay_exact(R_ref, v, t_ref, c, t):
    """Exact rational one-way delay of the constant-velocity target: s = t_r solves c (t - s) = R_ref + v (s - t_ref)."""
    R_ref, v, t_ref, c, t = F(R_ref), F(v), F(t_ref), F(c), F(t)
    s = (c * t - R_ref + v * t_ref) / (c + v)
    assert c * (t - s) == R_ref + v * (s - t_ref)
    return t - s


# --------------------------------------------------------------------------- tests of the oracles themselves
def test_frac_conversion_is_exact_and_signed():
    for v in (0.1, -0.1, 3.0, -3.0, 1e-30, -1e30, 0.0):
        with mp.workdps(DPS):
            assert _frac(mp.mpf(v)) == F(v)
    with mp.workdps(DPS):
        x = mp.mpf(1) / 3
        assert abs(_frac(-x) + _frac(x)) == 0 and _frac(-x) < 0


def test_oracle_zero_amplitude_is_exact_static():
    s = osc_state(1.5, 0.0, 0.2, 0.3, 0.0, 12345.678, 299_792_458.0)
    assert abs(s["delta"] - F(1.5) / F(299_792_458.0)) < F(1, 10 ** 50)


def test_oracle_root_residual_and_causality_in_extreme_scaled_scene():
    # scaled scene c = 1000 m/s, |v|max = 0.9 c: residual at 45 digits, |v(t_r)| < c, 0 <= delta <= R / (c - vmax)
    R_mean, x_r, f_m, c = 400.0, 286.0, 0.5, 1000.0
    vmax = 2 * float(mp.pi) * f_m * x_r
    for t in (0.0, 0.123, 7.77, 1e5 + 0.25):
        s = osc_state(R_mean, x_r, f_m, 0.4, 0.0, t, c)
        assert abs(F(c) * s["delta"] - s["R_r"]) < F(1, 10 ** 45)
        assert abs(s["v_r"]) < c
        assert 0 <= s["delta"] <= s["R_t"] / F(c - vmax) * (1 + F(1, 10 ** 12))


def test_oracle_kappa_difference_matches_formula_in_oracle():
    # the oracle's own consistency: Richardson derivative of t_tx equals (1 - beta_r)/(1 + beta_r) of the root
    args = (400.0, 286.0, 0.5, 0.4, 0.0, 1.25, 1000.0)
    k_fd = osc_kappa_by_difference(*args)
    k_f = osc_state(*args)["kappa"]
    assert abs(k_fd - k_f) < F(1, 10 ** 15)
