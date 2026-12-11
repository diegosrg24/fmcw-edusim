"""Increment 5.5: tests ADDED AFTER THE INDEPENDENT CODE REVIEW (docs/reviews/5.5_code_review.md, R5.5C-01..11;
record section 11). They close the test gaps the review demonstrated with surviving reviewer mutants R-A..R-K. Oracles
written here: exact rational arithmetic (fractions.Fraction) and closed forms of record (3.6), (7.2)-(7.7), 10.2.
Every number is SYNTHETIC; every parameter is an ASSUMED educational value.
"""
import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import test_stage4_integration as T44
import test_stage5_noise as T
from fmcwsim import iq
from fmcwsim import mixer_noise as mn
from fmcwsim import waveform as wf

U = T.U
ABS = 64.0 * float(np.finfo(float).smallest_subnormal)


def _cfg(sp=None, eI2=0.0, eQ2=None, fadd=None, c=0.0, **kw):
    return mn.MixerNoiseConfig(rf_noise=sp, additive_density_v2_hz=eI2, additive_density_q_v2_hz=eQ2,
                               additive_band_hz=fadd, additive_iq_correlation=c, **kw)


# ============================================================================ R5.5C-01 I/Q bound values
def test_r01_iq_bounds_exact_and_valued_large_imbalance():
    """var_I, var_Q and covariance against EXACT rationals with large imbalance (1 + eps = 50, phi_e = 1.3 rad),
    rho = 0.37 and correlated additive noise; every I/Q bound equals its record 10.2 / (10.1') expression."""
    iqc = iq.IQConfig(gain_error=49.0, phase_error_rad=1.3)
    oe, spe = 1.0 + iqc.gain_error, math.sin(iqc.phase_error_rad)
    eI2, eQ2, c = 3e-17, 7e-17, 0.45
    rng = np.random.default_rng(91)
    for _ in range(40):
        f0 = float(rng.uniform(2.4e9, 2.5e9))
        fa = f0 + float(rng.uniform(-1.5e8, -5e7))
        fb = fa + float(rng.uniform(1.5e8, 2.5e8))
        bands = [(e - 0.25, e + 0.25) for e in (fa + f0, fb + f0, fb - f0, f0 - fa)] + [(0.0, 1e5)]
        N0 = float(rng.uniform(1e-21, 1e-19))
        sp = mn.RFNoiseSpectrum(density_w_hz=N0, f_low_hz=fa, f_high_hz=fb, impedance_ohm=T.R_RF)
        q = mn.mixer_noise_iq(T.CONVR, iqc, wf.CWWaveform(f0), T.R_RF, _cfg(sp, eI2, eQ2, 6e9, c), bands_hz=bands)
        g = q.voltage_conversion
        g2, s0, rho = g * g, N0 * T.R_RF, 0.37
        gs = Fr(g) ** 2 * Fr(N0) * Fr(T.R_RF)
        for k, (f1, f2) in enumerate(bands):
            up, lo, sm = T._exact_parts(fa, fb, f0, f1, f2)
            Vc = gs * (up + lo + Fr(rho) ** 2 * sm)
            L = Fr(f2) - Fr(f1)
            vI = Vc + Fr(eI2) * L
            vQ = Fr(oe) ** 2 * Vc + Fr(eQ2) * L
            cad = Fr(c) * Fr(math.sqrt(eI2)) * Fr(math.sqrt(eQ2)) * L
            cov = -Fr(oe) * Fr(spe) * Vc + cad
            assert abs(Fr(q.band_variance_i_v2[k]) - vI) <= Fr(q.band_error_bound_i_v2[k])
            assert abs(Fr(q.band_variance_q_v2[k]) - vQ) <= Fr(q.band_error_bound_q_v2[k])
            assert abs(Fr(q.band_covariance_iq_v2[k]) - cov) <= Fr(q.band_covariance_error_bound_v2[k])
            # the reported bounds are the stated expressions (a vacuous or rescaled bound fails)
            S = f0 + fa + fb + f1 + f2
            edge = 3 * U * S * g2 * s0 * (2 + rho * rho)
            Vc_f, cad_f = float(Vc), float(cad)
            assert math.isclose(q.band_error_bound_i_v2[k], 32 * U * q.band_variance_i_v2[k] + edge + ABS, rel_tol=1e-9)
            assert math.isclose(q.band_error_bound_q_v2[k],
                                32 * U * q.band_variance_q_v2[k] + oe * oe * (edge + ABS), rel_tol=1e-9)
            sa = abs(oe * spe)
            exp_c = sa * (32 * U * Vc_f + edge) * (1 + 8 * U) + 16 * U * (sa * Vc_f + abs(cad_f)) + (1 + sa) * ABS
            assert math.isclose(q.band_covariance_error_bound_v2[k], exp_c, rel_tol=1e-9)


# ============================================================================ R5.5C-02 domain guards
def test_r02_underflow_and_overflow_refused():
    tiny_sub = float(np.finfo(float).smallest_subnormal)
    with pytest.raises(ValueError):
        mn.RFNoiseSpectrum(density_w_hz=tiny_sub, f_low_hz=800.0, f_high_hz=1200.0, impedance_ohm=1.5)
    with pytest.raises(ValueError):
        mn.RFNoiseSpectrum(density_w_hz=1e300, f_low_hz=800.0, f_high_hz=1200.0, impedance_ohm=1e12)
    sp = mn.RFNoiseSpectrum(density_w_hz=1e-300, f_low_hz=800.0, f_high_hz=1200.0, impedance_ohm=1.0)
    with pytest.raises(ValueError):                                     # g^2 s0 = 2.5e-301 could underflow
        mn.mixer_noise_real(T.MULT, T.CW_S, 1.0, _cfg(sp), bands_hz=[(0.0, 100.0)])
    for e2 in (1e-310, 1e300):
        with pytest.raises(ValueError):
            _cfg(None, e2, fadd=1e3)
    ok = mn.mixer_noise_real(T.MULT, T.CW_S, T.R_RF, _cfg(T._spec()), bands_hz=[(0.0, 100.0)])
    assert np.isfinite(ok.band_error_bound_v2[0]) and ok.band_error_bound_v2[0] > 0


# ============================================================================ R5.5C-03 accepted coefficients (O3)
@pytest.mark.parametrize("eps,pe", [(1e-12, 0.0), (0.0, 1e-9), (0.04, 0.07), (0.0, 0.0)])
def test_r03_coefficients_from_accepted_iq_module(eps, pe):
    a5, b5 = iq.iq_coefficients(eps, pe)[:2]
    sp = T._spec(1e-18, 1000.0, 1300.0)
    q = mn.mixer_noise_iq(T.MULT, iq.IQConfig(gain_error=eps, phase_error_rad=pe), T.CW_S, T.R_RF, _cfg(sp),
                          frequencies_hz=[-100.0, 100.0])
    assert q.a == a5 and q.b == b5
    s0 = 1e-18 * T.R_RF
    img = 4 * 0.25 * abs(b5) ** 2 * s0 / 2                             # image term 4 g^2 |b|^2 A at f = -100 Hz
    assert abs(q.s_z_v2_hz[0] - img) <= 1e-12 * img + 0.0
    assert math.isclose(q.s_z_v2_hz[1], 4 * 0.25 * abs(a5) ** 2 * s0 / 2, rel_tol=1e-12)


# ============================================================================ R5.5C-04 per-branch NaN domain
def test_r04_additive_domain_per_branch_and_never_half_nan():
    sp = T._spec(1e-18, 800.0, 1200.0)
    # real mixer: e_I = 0 < e_Q; the Q density does not apply to the real mixer
    r = mn.mixer_noise_real(T.MULT, T.CW_S, T.R_RF, _cfg(sp, 0.0, 1e-17, 1000.0), frequencies_hz=[2000.0],
                            bands_hz=[(1500.0, 2500.0)])
    assert np.isfinite(r.psd_v2_hz[0]) and r.psd_v2_hz[0] == r.converted_sum_psd_v2_hz[0]
    assert r.band_defined[0] and np.isfinite(r.band_variance_v2[0])
    # I/Q: e_Q = 0 < e_I beyond the band: S_QQ and var_Q defined, S_II and var_I undefined, S_IQ fully NaN
    q = mn.mixer_noise_iq(T.MULT, T.IMB, T.CW_S, T.R_RF, _cfg(sp, 1e-17, 0.0, 1000.0),
                          frequencies_hz=[2000.0, -2000.0, 500.0], bands_hz=[(1500.0, 2500.0)])
    assert np.isfinite(q.s_qq_v2_hz[0]) and np.isnan(q.s_ii_v2_hz[0])
    assert np.isfinite(q.band_variance_q_v2[0]) and np.isnan(q.band_variance_i_v2[0])
    siq = np.asarray(q.s_iq_v2_hz)
    assert np.isnan(siq[0].real) and np.isnan(siq[0].imag) and np.isnan(siq[1].real) and np.isnan(siq[1].imag)
    assert np.isfinite(siq[2].real) and np.isfinite(siq[2].imag)
    # c = 0, both densities > 0, beyond the band: no half-NaN complex value anywhere
    q2 = mn.mixer_noise_iq(T.MULT, T.IMB, T.CW_S, T.R_RF, _cfg(sp, 1e-17, 2e-17, 1000.0),
                           frequencies_hz=np.linspace(-2500.0, 2500.0, 51))
    for k_ in ("s_iq_v2_hz", "c_z_v2_hz"):
        z = np.asarray(getattr(q2, k_))
        assert np.array_equal(np.isnan(z.real), np.isnan(z.imag)), k_


# ============================================================================ R5.5C-05 / R-J metadata of I/Q
def test_r05_iq_result_reports_rho_and_impedances():
    sp = T._spec()
    for m, flag in ((T.CONV, False), (T.CONVR, True), (T.MULT, False)):
        r = mn.mixer_noise_real(m, T.CW_S, T.R_RF, _cfg(sp), bands_hz=[(0.0, 100.0)])
        q = mn.mixer_noise_iq(m, T.IMB, T.CW_S, T.R_RF, _cfg(sp), bands_hz=[(0.0, 100.0)])
        for res in (r, q):
            assert res.rho_split_applied is flag
            assert res.sum_to_difference_ratio == T._rho(m)
            assert res.rf_impedance_ohm == T.R_RF and res.if_impedance_ohm == m.if_impedance_ohm
            assert set(res.kinds) <= {f for f in res.__dataclass_fields__}


# ============================================================================ R-A cross-spectrum with rho
def test_ra_band_cross_spectrum_with_rho():
    fa, fb, N0 = 870.0, 1290.0, 1e-18
    s0 = N0 * T.R_RF
    bands = [(0.0, 500.0), (1800.0, 2400.0), (0.0, 3000.0)]
    q = mn.mixer_noise_iq(T.CONVR, T.IMB, T.CW_S, T.R_RF, _cfg(T._spec(N0, fa, fb)), bands_hz=bands)
    g2, rho = T._g(T.CONVR, T.R_RF) ** 2, 0.37
    oe, pe = 1 + T.IMB.gain_error, T.IMB.phase_error_rad
    for k, (f1, f2) in enumerate(bands):
        up, lo, sm = (x / s0 for x in T._parts(fa, fb, s0, T.F0S, f1, f2))
        exp = oe * g2 * (s0 / 2) * complex(-math.sin(pe) * (up + lo + rho * rho * sm),
                                           math.cos(pe) * (up - lo - rho * rho * sm))
        assert abs(complex(q.band_cross_spectrum_iq_v2[k]) - exp) <= 1e-12 * abs(exp)


# ============================================================================ R-B feedthrough PSD points
def test_rb_feedthrough_refuses_psd_points():
    cfg = _cfg(T._spec(1e-18, 800.0, 1200.0), rf_feedthrough_present=True)
    r = mn.mixer_noise_real(T.MULT, T.CW_S, T.R_RF, cfg, frequencies_hz=[100.0, 900.0, 1100.0, 1500.0])
    assert list(np.isnan(np.asarray(r.psd_v2_hz))) == [False, True, True, False]
    q = mn.mixer_noise_iq(T.MULT, T.IMB, T.CW_S, T.R_RF, cfg, frequencies_hz=[-900.0, -100.0, 1100.0, 1500.0])
    for k_ in ("s_ii_v2_hz", "s_qq_v2_hz", "s_iq_v2_hz"):
        assert list(np.isnan(np.real(np.asarray(getattr(q, k_))))) == [True, False, True, False], k_


# ============================================================================ R-C / R-H / R5.5C-08 proper flag
def test_rc_rh_proper_flag():
    sp = T._spec()
    assert mn.mixer_noise_iq(T.MULT, T.IDEAL, T.CW_S, T.R_RF, _cfg(sp, 1e-17, 1e-17, 3000.0)).proper is True
    assert mn.mixer_noise_iq(T.MULT, T.IDEAL, T.CW_S, T.R_RF, _cfg(sp, 1e-17, 2e-17, 3000.0)).proper is False
    assert mn.mixer_noise_iq(T.MULT, T.IDEAL, T.CW_S, T.R_RF, _cfg(sp, 1e-17, 1e-17, 3000.0, c=0.3)).proper is False
    assert mn.mixer_noise_iq(T.MULT, T.IMB, T.SAW_S, T.R_RF, _cfg(sp)).proper is None
    # zero RF density: converted noise is exactly zero for any LO (record 11, R5.5C-08)
    z = mn.RFNoiseSpectrum(density_w_hz=0.0, f_low_hz=800.0, f_high_hz=1200.0, impedance_ohm=T.R_RF)
    r0 = mn.mixer_noise_real(T.MULT, T.SAW_S, T.R_RF, _cfg(z), frequencies_hz=[100.0], bands_hz=[(0.0, 100.0)])
    assert r0.converted_evaluated and r0.psd_v2_hz[0] == 0.0 and r0.band_variance_v2[0] == 0.0
    assert mn.mixer_noise_iq(T.MULT, T.IMB, T.SAW_S, T.R_RF, _cfg(z)).proper is True


# ============================================================================ R-D additive mask on |f|
def test_rd_iq_additive_band_is_symmetric():
    q = mn.mixer_noise_iq(T.MULT, T.IMB, T.CW_S, T.R_RF, _cfg(None, 2e-17, 5e-17, 3000.0),
                          frequencies_hz=[-3100.0, -2900.0, 2900.0, 3100.0])
    assert list(np.isnan(np.asarray(q.s_ii_v2_hz))) == [True, False, False, True]


# ============================================================================ R-E overlap boundary
def test_re_rho_overlap_boundary_is_refused():
    edge = mn.mixer_noise_real(T.CONVR, T.CW_S, T.R_RF, _cfg(T._spec(1e-18, 100.0, 2100.0)), bands_hz=[(0.0, 50.0)])
    assert not edge.converted_evaluated and "overlap" in edge.converted_reason
    inside = mn.mixer_noise_real(T.CONVR, T.CW_S, T.R_RF, _cfg(T._spec(1e-18, 100.0, 2099.0)), bands_hz=[(0.0, 50.0)])
    assert inside.converted_evaluated


# ============================================================================ R-I centre consistency
def test_ri_bridge_refuses_a_different_centre():
    r4 = T44._run(T44._cfg4())
    fc = r4.matched_source_noise_budget.noise.passband_center_hz
    with pytest.raises(ValueError):
        mn.rf_noise_from_stage4(r4, passband_center_hz=fc + 1e6)
    assert mn.rf_noise_from_stage4(r4, passband_center_hz=fc).f_low_hz == mn.rf_noise_from_stage4(r4).f_low_hz


# ============================================================================ R5.5C-11 read-only metadata
def test_r11_metadata_read_only():
    r = mn.mixer_noise_real(T.MULT, T.CW_S, T.R_RF, _cfg(T._spec()), bands_hz=[(0.0, 100.0)])
    q = mn.mixer_noise_iq(T.MULT, T.IMB, T.CW_S, T.R_RF, _cfg(T._spec()), bands_hz=[(0.0, 100.0)])
    for res in (r, q):
        for k_ in ("units", "kinds", "conventions", "reference_planes", "provenance"):
            with pytest.raises(TypeError):
                getattr(res, k_)["x"] = "y"
