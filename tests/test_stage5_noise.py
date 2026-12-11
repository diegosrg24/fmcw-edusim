"""Increment 5.5: mixer noise (record docs/reviews/5.5_mixer_noise_validation.md).

PRE-REGISTERED (committed before fmcwsim/mixer_noise.py exists). T1-T24 map to the record section 9.2. None of the
oracles shares code with fmcwsim.mixer_noise:
  O1 closed-form overlap integrals of (3.6), (7.2)-(7.7) written here (interval arithmetic);
  O2 multisine surrogate: direct time-domain product, FFT bin powers, disjoint sideband images (exact band powers);
  O3 the accepted 5.2 widely linear coefficients a, b;
  O4 the accepted Stage 4 noise output;
  O5 the accepted 5.1 conversion fields;
  O6 (record section 10) exact rational arithmetic (fractions.Fraction) for the T24 rounding bound, and a test-local
     Gaussian Monte-Carlo generator (T26; the module itself never generates samples).
Section 10 amendments (derivation review R5.5D-01..14, before the module existed): T3, T10, T11, T15 and T24 made
stricter; T25-T27 added. No check was removed or loosened.
Every noise density, temperature, bandwidth and correlation is an ASSUMED educational value; laboratory values are
UNKNOWN. Every number is SYNTHETIC.
"""
import dataclasses
import math
import subprocess
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
import pytest

import test_nb_b3_rx_noise as T43
import test_stage4_integration as T44
import test_stage5_delay as T53
import test_stage5_mixer as T51
from fmcwsim import iq
from fmcwsim import mixer as mx
from fmcwsim import mixer_noise as mn
from fmcwsim import stage4 as s4
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
U = EPS / 2
K_B = 1.380649e-23
T0 = 290.0
ROOT = Path(__file__).resolve().parents[1]
BASELINE = "3ac97cf"                                       # 5.4 closure (record section 0)

MULT = T51.MULT                                            # multiplier, g = 0.5, R_IF = 50 ohm
CONV = T51.CONV                                            # conversion gain -6 dB, R_IF = 50 ohm (ASSUMED)
CONVR = dataclasses.replace(CONV, sum_to_difference_ratio=0.37)
IMB, IDEAL = T53.IMB, T53.IDEAL                            # eps = 0.04, phi_e = 0.07 rad (ASSUMED)
CW_S, SAW_S, TRI_S, SFCW_S = T51.CW_S, T51.SAW_S, T51.TRI_S, T51.SFCW_S
CW24 = T44.CW24
R_RF = 200.0                                               # ohm (EX_CHAIN R_M)
F0S = 1000.0                                               # scaled CW frequency


def _g(mixer, r_rf):
    """5.1 voltage conversion, written independently (record 5.1 section 2.3)."""
    if mixer.model == "multiplier":
        return mixer.k_m_per_v * mixer.lo_amplitude_v / 2.0
    return math.sqrt(10.0 ** (mixer.conversion_gain_db / 10.0) * mixer.if_impedance_ohm / r_rf)


def _rho(mixer):
    return 1.0 if mixer.sum_to_difference_ratio is None else mixer.sum_to_difference_ratio


def _spec(N0=1e-18, fa=800.0, fb=1200.0, r=R_RF):
    return mn.RFNoiseSpectrum(density_w_hz=N0, f_low_hz=fa, f_high_hz=fb, impedance_ohm=r)


def _ncfg(spec=None, e2=0.0, fadd=None, **kw):
    return mn.MixerNoiseConfig(rf_noise=spec, additive_density_v2_hz=e2, additive_band_hz=fadd, **kw)


# ============================================================================ O1: closed-form oracle
def _ov(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def _parts(fa, fb, s0, f0, f1, f2):
    """Integrals over the one-sided IF band [f1, f2] of the three parts of (3.6) (without g^2):
    upper sideband s(f0 + f), lower sideband s(f0 - f) for f < f0, sum region s(f - f0) for f > f0."""
    up = s0 * _ov(f0 + f1, f0 + f2, fa, fb)
    lo = s0 * _ov(f0 - min(f2, f0), f0 - min(f1, f0), fa, fb)
    sm = s0 * _ov(max(f1, f0) - f0, max(f2, f0) - f0, fa, fb)
    return up, lo, sm


def _sn(x, fa, fb, s0):
    """Two-sided RF voltage PSD S_n(x) = s(|x|)/2 of the rectangle."""
    return s0 / 2.0 if fa <= abs(x) <= fb else 0.0


def _AB(f, fa, fb, s0, f0, rho):
    """A = S_n(f - f0), B = S_n(f + f0) with the rho^2 weights of record 3.5 (sum contributions)."""
    a = _sn(f - f0, fa, fb, s0) * (rho * rho if f - f0 > 0 else 1.0)
    b = _sn(f + f0, fa, fb, s0) * (rho * rho if f + f0 < 0 else 1.0)
    return a, b


def _ab(iqc):
    e, p = iqc.gain_error, iqc.phase_error_rad
    return (1 + (1 + e) * np.exp(-1j * p)) / 2, (1 - (1 + e) * np.exp(1j * p)) / 2


# ============================================================================ O2: multisine surrogate
def _multisine(fa, fb, s0, f0, mixer, iqc=None, step=4.0, seed=7, fs=16384, T=1.0):
    """RF cells [fa + k step, fa + (k+1) step] (fa, step multiples of 4 Hz), each carried by ONE tone at the cell edge
    + 1 Hz with the cell power s0 step and a random fixed-seed phase; record T = 1 s (integer periods). With
    f0 = 1002 Hz every cell edge maps to IF frequencies = 2 mod 4 Hz for BOTH sidebands and the sum region, while the
    upper-sideband images fall on 3 mod 4 and the lower-sideband images on 1 mod 4 (disjoint bins: no phase-dependent
    cross terms). Band edges = 2 mod 4 (or 0 Hz) therefore give EXACT band powers (record O2).
    Returns the per-branch FFT coefficients (X = rfft / n) and the bin frequencies."""
    rng = np.random.default_rng(seed)
    n = int(fs * T)
    t = np.arange(n) / fs
    fr = np.arange(fa + 1.0, fb, step)
    amp = math.sqrt(2.0 * s0 * step)
    ph = rng.uniform(0, 2 * math.pi, fr.size)
    x = np.zeros(n)
    for f_, p_ in zip(fr, ph):
        x += amp * np.cos(2 * math.pi * f_ * t + p_)
    km, alo = mixer.k_m_per_v, mixer.lo_amplitude_v
    th = 0.3
    vi = km * x * alo * np.cos(2 * math.pi * f0 * t + th)
    out = [vi]
    if iqc is not None:
        vq = (1 + iqc.gain_error) * km * x * alo * np.cos(2 * math.pi * f0 * t + th + math.pi / 2 + iqc.phase_error_rad)
        out.append(vq)
    X = [np.fft.rfft(v) / n for v in out]
    return X, np.fft.rfftfreq(n, 1 / fs)


def _bin_var(X, fr, f1, f2):
    m = (fr >= f1) & (fr <= f2) & (fr > 0)
    return float(np.sum(2 * np.abs(X[m]) ** 2))


def _bin_cov(XI, XQ, fr, f1, f2):
    m = (fr >= f1) & (fr <= f2) & (fr > 0)
    return float(np.sum(2 * np.real(XI[m] * np.conj(XQ[m]))))


# ============================================================================ T1 zero noise
def test_t1_zero_noise_is_exactly_zero():
    r = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(), frequencies_hz=[0.0, 100.0, 900.0, 2100.0],
                            bands_hz=[(0.0, 300.0), (1800.0, 2200.0)])
    assert np.all(np.asarray(r.psd_v2_hz) == 0.0) and np.all(np.asarray(r.band_variance_v2) == 0.0)
    assert r.converted_evaluated and np.all(np.asarray(r.band_power_w) == 0.0)
    q = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, _ncfg(), frequencies_hz=[-500.0, 0.0, 500.0], bands_hz=[(0.0, 300.0)])
    for k in ("s_ii_v2_hz", "s_qq_v2_hz", "s_iq_v2_hz", "s_z_v2_hz", "c_z_v2_hz", "band_variance_i_v2",
              "band_variance_q_v2", "band_covariance_iq_v2"):
        assert np.all(np.asarray(getattr(q, k)) == 0), k


# ============================================================================ T2 additive alone, every waveform
@pytest.mark.parametrize("w", [CW_S, SAW_S, TRI_S, SFCW_S], ids=["cw", "saw", "tri", "sfcw"])
def test_t2_additive_noise_alone_on_every_waveform(w):
    e2, fadd = 3e-17, 5000.0
    r = mn.mixer_noise_real(MULT, w, R_RF, _ncfg(e2=e2, fadd=fadd), frequencies_hz=[0.0, 10.0, 4999.0, 5001.0],
                            bands_hz=[(100.0, 2100.0), (4000.0, 6000.0)])
    p = np.asarray(r.psd_v2_hz)
    assert np.allclose(p[:3], e2, rtol=4 * U, atol=0) and np.isnan(p[3])
    assert list(np.asarray(r.additive_defined)) == [True, True, True, False]
    bv = np.asarray(r.band_variance_v2)
    assert math.isclose(bv[0], e2 * 2000.0, rel_tol=4 * U) and np.isnan(bv[1])
    assert math.isclose(np.asarray(r.band_power_w)[0], e2 * 2000.0 / MULT.if_impedance_ohm, rel_tol=8 * U)


# ============================================================================ T3 units and R_IF
def test_t3_units_and_if_impedance():
    s = _spec()
    r1 = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(s), bands_hz=[(0.0, 150.0)])
    m2 = dataclasses.replace(MULT, if_impedance_ohm=100.0)
    r2 = mn.mixer_noise_real(m2, CW_S, R_RF, _ncfg(s), bands_hz=[(0.0, 150.0)])
    assert np.allclose(r1.band_variance_v2, r2.band_variance_v2, rtol=4 * U, atol=0)
    assert np.allclose(np.asarray(r2.band_power_w) * 2, r1.band_power_w, rtol=8 * U, atol=0)
    assert np.allclose(r1.band_power_w, np.asarray(r1.band_variance_v2) / MULT.if_impedance_ohm, rtol=4 * U, atol=0)
    assert "V^2/Hz" in r1.units["psd_v2_hz"] and r1.units["band_power_w"].startswith("W")
    # record 10.5 (R5.5D-05): conversion-gain model, g^2 = G_c R_IF / R_RF: doubling R_IF doubles V^2/Hz, power unchanged
    c1 = mn.mixer_noise_real(CONV, CW_S, R_RF, _ncfg(s), bands_hz=[(0.0, 150.0)])
    c2 = mn.mixer_noise_real(dataclasses.replace(CONV, if_impedance_ohm=2 * CONV.if_impedance_ohm), CW_S, R_RF,
                             _ncfg(s), bands_hz=[(0.0, 150.0)])
    assert math.isclose(c2.band_variance_v2[0], 2 * c1.band_variance_v2[0], rel_tol=8 * U)
    assert math.isclose(c2.band_power_w[0], c1.band_power_w[0], rel_tol=8 * U)


# ============================================================================ T4 translation
def test_t4_frequency_translation_band_above_lo():
    fa, fb, N0 = 1100.0, 1300.0, 2e-18
    s0 = N0 * R_RF
    f = np.array([50.0, 99.0, 101.0, 299.0, 301.0, 2050.0, 2099.0, 2101.0, 2299.0, 2301.0])
    r = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec(N0, fa, fb)), frequencies_hz=f)
    g2 = 0.25
    exp = np.array([g2 * s0 if (100 <= x <= 300 or 2100 <= x <= 2300) else 0.0 for x in f])
    assert np.allclose(r.psd_v2_hz, exp, rtol=1e-12, atol=0)
    assert np.allclose(np.asarray(r.converted_difference_psd_v2_hz) + np.asarray(r.converted_sum_psd_v2_hz),
                       r.psd_v2_hz, rtol=1e-12, atol=0)
    assert np.all(np.asarray(r.converted_sum_psd_v2_hz)[f < 1000] == 0)


# ============================================================================ T5 both sidebands (DSB vs SSB)
@pytest.mark.parametrize("fa,fb,dens", [(800.0, 1200.0, 2.0), (1000.0, 1400.0, 1.0), (900.0, 1300.0, None)],
                         ids=["centred", "above", "offcentre"])
def test_t5_both_sidebands(fa, fb, dens):
    N0 = 1e-18
    s0 = N0 * R_RF
    f = np.array([10.0, 50.0, 90.0, 150.0, 250.0, 350.0])
    r = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec(N0, fa, fb)), frequencies_hz=f)
    g2 = 0.25
    if dens is not None:
        m = f < min(abs(fb - F0S), abs(fa - F0S)) if fa < F0S else (f > fa - F0S) & (f < fb - F0S)
        assert np.allclose(np.asarray(r.psd_v2_hz)[m], dens * g2 * s0, rtol=1e-12, atol=0)
    exp = [g2 * ((s0 if fa <= F0S + x <= fb else 0) + (s0 if fa <= F0S - x <= fb else 0)) for x in f]
    assert np.allclose(r.psd_v2_hz, exp, rtol=1e-12, atol=0)


# ============================================================================ T6 multisine oracle O2
def test_t6_multisine_real_and_iq():
    fa, fb, N0, f0 = 800.0, 1200.0, 1e-6, 1002.0
    s0 = N0 * R_RF
    cw = wf.CWWaveform(f0)
    X, fr = _multisine(fa, fb, s0, f0, MULT, iqc=IMB)
    bands = [(0.0, 122.0), (122.0, 262.0), (1702.0, 2302.0), (0.0, 3002.0)]
    r = mn.mixer_noise_real(MULT, cw, R_RF, _ncfg(_spec(N0, fa, fb)), bands_hz=bands)
    q = mn.mixer_noise_iq(MULT, IMB, cw, R_RF, _ncfg(_spec(N0, fa, fb)), bands_hz=bands)
    for k, (f1, f2) in enumerate(bands):
        vi, vq = _bin_var(X[0], fr, f1, f2), _bin_var(X[1], fr, f1, f2)
        c = _bin_cov(X[0], X[1], fr, f1, f2)
        assert math.isclose(r.band_variance_v2[k], vi, rel_tol=1e-9)
        assert math.isclose(q.band_variance_i_v2[k], vi, rel_tol=1e-9)
        assert math.isclose(q.band_variance_q_v2[k], vq, rel_tol=1e-9)
        assert abs(q.band_covariance_iq_v2[k] - c) <= 1e-9 * math.sqrt(vi * vq)


# ============================================================================ T7 gain scaling and O5
def test_t7_gain_scaling_and_accepted_conversion():
    s = _spec()
    b = [(0.0, 150.0)]
    base = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(s), bands_hz=b).band_variance_v2[0]
    m2 = dataclasses.replace(MULT, lo_amplitude_v=1.0)
    m3 = dataclasses.replace(MULT, k_m_per_v=4.0)
    for m in (m2, m3):
        assert math.isclose(mn.mixer_noise_real(m, CW_S, R_RF, _ncfg(s), bands_hz=b).band_variance_v2[0], 4 * base,
                            rel_tol=1e-12)
    c1 = mn.mixer_noise_real(CONV, CW_S, R_RF, _ncfg(s), bands_hz=b)
    c2 = mn.mixer_noise_real(dataclasses.replace(CONV, conversion_gain_db=CONV.conversion_gain_db + 10 * math.log10(2)),
                             CW_S, R_RF, _ncfg(s), bands_hz=b)
    assert math.isclose(c2.band_variance_v2[0], 2 * c1.band_variance_v2[0], rel_tol=1e-12)
    cfg = T51._cfg(CW_S, [T44.TS(1.0)], ant=T51.ANT_S, c=T51.C_S)
    acc = mx.mix_real(s4.simulate(cfg, np.array([0.0123])), CONV)
    rn_ = mn.mixer_noise_real(CONV, CW_S, acc.rf_impedance_ohm, _ncfg(_spec(r=acc.rf_impedance_ohm)), bands_hz=b)
    assert math.isclose(rn_.voltage_conversion, acc.voltage_conversion, rel_tol=1e-12)
    assert math.isclose(rn_.conversion_gain, acc.conversion_gain, rel_tol=1e-12)
    assert math.isclose(_g(CONV, acc.rf_impedance_ohm), acc.voltage_conversion, rel_tol=1e-12)


# ============================================================================ T8 power bookkeeping (3.7)
@pytest.mark.parametrize("mixer", [MULT, CONV, CONVR], ids=["mult", "conv", "conv_rho"])
def test_t8_power_bookkeeping(mixer):
    fa, fb, N0 = 800.0, 1200.0, 1e-18
    r = mn.mixer_noise_real(mixer, CW_S, R_RF, _ncfg(_spec(N0, fa, fb)), bands_hz=[(0.0, 900.0), (900.0, 3000.0)])
    g = _g(mixer, R_RF)
    Gc = g * g * R_RF / mixer.if_impedance_ohm
    NRF = N0 * (fb - fa)
    assert math.isclose(r.band_power_w[0], Gc * NRF, rel_tol=1e-12)
    assert math.isclose(r.band_power_w[1], _rho(mixer) ** 2 * Gc * NRF, rel_tol=1e-12)


# ============================================================================ T9 band additivity
def test_t9_band_additivity_and_closed_form():
    fa, fb, N0 = 870.0, 1290.0, 1e-18
    s0 = N0 * R_RF
    edges = [0.0, 37.0, 129.0, 290.0, 1000.0, 1870.0, 2290.0, 4000.0]
    bands = list(zip(edges[:-1], edges[1:]))
    r = mn.mixer_noise_real(CONVR, CW_S, R_RF, _ncfg(_spec(N0, fa, fb)), bands_hz=bands + [(0.0, 4000.0)])
    v = np.asarray(r.band_variance_v2)
    assert math.isclose(v[:-1].sum(), v[-1], rel_tol=1e-12)
    g2, rho = _g(CONVR, R_RF) ** 2, 0.37
    for k, (f1, f2) in enumerate(bands):
        up, lo, sm = _parts(fa, fb, s0, F0S, f1, f2)
        assert math.isclose(v[k], g2 * (up + lo + rho * rho * sm), rel_tol=1e-12, abs_tol=0.0)


# ============================================================================ T10 Stage 4 bridge (O4) and refusals
def test_t10_stage4_bridge_and_refusals():
    cfg = T44._cfg4()
    r4 = T44._run(cfg)
    sp = mn.rf_noise_from_stage4(r4)
    assert sp.source == "stage4_equivalent_rectangle"
    Bn, fc = cfg.noise.noise_bandwidth_hz, cfg.noise.passband_center_hz
    assert math.isclose(sp.f_low_hz, fc - Bn / 2, rel_tol=4 * U) and math.isclose(sp.f_high_hz, fc + Bn / 2, rel_tol=4 * U)
    assert sp.impedance_ohm == r4.output_impedance_ohm
    assert math.isclose(sp.density_w_hz * (sp.f_high_hz - sp.f_low_hz), r4.output_noise_power_w, rel_tol=1e-12)
    assert math.isclose(sp.density_w_hz, r4.noise_result.budget.output_noise_psd_w_hz, rel_tol=4 * U)
    assert sp.density_w_hz == r4.matched_source_noise_budget.output_noise_psd_w_hz      # record 10.5 (R5.5D-08)
    r_mm = T44._run(T44._cfg4(ant=T44._ant(10.0, mismatch=0.5)))
    assert math.isfinite(r_mm.matched_source_noise_budget.output_noise_psd_w_hz)       # refusal must come from the predicate
    r_b0 = T44._run(T44._cfg4(noise=T43._noise(B=0.0, fc=None)))
    with pytest.raises(ValueError):
        mn.rf_noise_from_stage4(r_b0, passband_center_hz=fc)
    with pytest.raises(ValueError, match="noise"):
        mn.rf_noise_from_stage4(T44._run(T44._cfg4(noise=None)))
    nc = dataclasses.replace(cfg.noise, passband_center_hz=None)
    r_nc = T44._run(T44._cfg4(noise=nc))
    with pytest.raises(ValueError, match="centre|center"):
        mn.rf_noise_from_stage4(r_nc)
    assert mn.rf_noise_from_stage4(r_nc, passband_center_hz=fc).f_low_hz == sp.f_low_hz
    with pytest.raises(ValueError, match="match"):
        mn.rf_noise_from_stage4(T44._run(T44._cfg4(ant=T44._ant(10.0, mismatch=0.5))))
    with pytest.raises(ValueError):
        mn.rf_noise_from_stage4(r_nc, passband_center_hz=Bn / 2)


# ============================================================================ T11 no double counting
def test_t11_no_double_counting():
    r4 = T44._run(T44._cfg4())
    sp = mn.rf_noise_from_stage4(r4)
    b = r4.noise_result.budget
    assert sp.density_w_hz == b.output_noise_psd_w_hz                  # no k T term added
    assert sp.density_w_hz < b.output_noise_psd_w_hz + K_B * T0 * 0.5
    with pytest.raises(ValueError, match="double"):
        mn.MixerNoiseConfig(rf_noise=sp, additive_density_v2_hz=1e-18, additive_band_hz=1e6,
                            stage4_includes_mixer_noise=True)
    # record 10.5 (R5.5D-09): a Stage 4 chain that already contains the mixer is not upstream of the mixer
    with pytest.raises(ValueError, match="double"):
        mn.MixerNoiseConfig(rf_noise=sp, stage4_includes_mixer_noise=True)
    mn.MixerNoiseConfig(rf_noise=_spec(), stage4_includes_mixer_noise=True)        # declared spectrum at the RF port


# ============================================================================ T12 no SNR
def test_t12_no_snr_fields():
    r = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec()), bands_hz=[(0.0, 100.0)])
    q = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, _ncfg(_spec()), bands_hz=[(0.0, 100.0)])
    for res in (r, q):
        names = [f.name for f in dataclasses.fields(res)]
        assert not any("snr" in n.lower() for n in names)
        assert not any("signal" in n.lower() for n in names)


# ============================================================================ T13 Hermitian, PSD matrix
@pytest.mark.parametrize("c", [-1.0, -0.3, 0.0, 1.0])
def test_t13_spectral_matrix_hermitian_psd(c):
    f = np.linspace(-2600.0, 2600.0, 1041)
    cfg = _ncfg(_spec(1e-18, 870.0, 1290.0), e2=2e-17, fadd=3000.0, additive_iq_correlation=c,
                additive_density_q_v2_hz=3e-17)
    q = mn.mixer_noise_iq(CONVR, IMB, CW_S, R_RF, cfg, frequencies_hz=f)
    sii, sqq, siq = np.asarray(q.s_ii_v2_hz), np.asarray(q.s_qq_v2_hz), np.asarray(q.s_iq_v2_hz)
    assert np.all(sii >= 0) and np.all(sqq >= 0)
    q2 = mn.mixer_noise_iq(CONVR, IMB, CW_S, R_RF, cfg, frequencies_hz=-f)
    assert np.array_equal(np.asarray(q2.s_iq_v2_hz), np.conj(siq))
    det = sii * sqq - np.abs(siq) ** 2
    assert np.all(det >= -1e-12 * np.max(sii * sqq))


# ============================================================================ T14 widely linear (O3)
@pytest.mark.parametrize("iqc", [IDEAL, IMB], ids=["ideal", "imb"])
@pytest.mark.parametrize("mixer", [MULT, CONVR], ids=["mult", "conv_rho"])
def test_t14_complex_psd_and_pseudo_psd(iqc, mixer):
    fa, fb, N0 = 870.0, 1290.0, 1e-18
    s0 = N0 * R_RF
    f = np.array([-2200.0, -900.0, -250.0, -100.0, -10.0, 10.0, 100.0, 250.0, 900.0, 2200.0])
    q = mn.mixer_noise_iq(mixer, iqc, CW_S, R_RF, _ncfg(_spec(N0, fa, fb)), frequencies_hz=f)
    a, b = _ab(iqc)
    a2, b2 = complex(np.asarray(q.a)), complex(np.asarray(q.b))
    assert abs(a2 - a) < 1e-15 and abs(b2 - b) < 1e-15
    g2 = _g(mixer, R_RF) ** 2
    for k, x in enumerate(f):
        A, B = _AB(x, fa, fb, s0, F0S, _rho(mixer))
        sz = 4 * g2 * (abs(a) ** 2 * B + abs(b) ** 2 * A)
        cz = 4 * g2 * a * b * (A + B)
        sc = 4 * g2 * s0
        assert abs(q.s_z_v2_hz[k] - sz) <= 1e-12 * sc and abs(q.c_z_v2_hz[k] - cz) <= 1e-12 * sc
    if iqc is IDEAL:
        assert np.all(np.asarray(q.c_z_v2_hz) == 0) and q.proper
        for k, x in enumerate(f):
            assert abs(q.s_z_v2_hz[k] - 4 * g2 * _AB(x, fa, fb, s0, F0S, _rho(mixer))[1]) <= 1e-12 * 4 * g2 * s0
    else:
        assert not q.proper


# ============================================================================ T15 correlation structure
def test_t15_correlation_structure():
    """Record 10.1 (R5.5D-01, R5.5D-12). Every statistic is TIME-AVERAGED (jointly cyclostationary I, Q)."""
    N0 = 1e-18
    s0, g2 = N0 * R_RF, 0.25
    sym = _spec(N0, 800.0, 1200.0)
    # (i) ideal, symmetric white, DIFFERENCE region: S_IQ = 0
    q = mn.mixer_noise_iq(MULT, IDEAL, CW_S, R_RF, _ncfg(sym), frequencies_hz=[-150.0, -50.0, 50.0, 150.0],
                          bands_hz=[(0.0, 150.0)])
    assert np.all(np.abs(np.asarray(q.s_iq_v2_hz)) <= 1e-12 * g2 * s0)
    # (ii) SUM region: S_IQ = (1+eps) g^2 [e^{-j Delta} A + e^{j Delta} B] = -j g^2 A (f > f0), coherence 1 (Hilbert pair)
    fsum = np.array([1850.0, 2000.0, 2150.0, -1850.0, -2150.0])
    q = mn.mixer_noise_iq(MULT, IDEAL, CW_S, R_RF, _ncfg(sym), frequencies_hz=fsum)
    sii, sqq, siq = np.asarray(q.s_ii_v2_hz), np.asarray(q.s_qq_v2_hz), np.asarray(q.s_iq_v2_hz)
    for k, x in enumerate(fsum):
        A, B = _AB(x, 800.0, 1200.0, s0, F0S, 1.0)
        assert abs(siq[k] - g2 * (-1j * A + 1j * B)) <= 1e-12 * g2 * s0
        assert abs(siq[k]) > 0.1 * g2 * s0
        assert math.isclose(abs(siq[k]) ** 2, sii[k] * sqq[k], rel_tol=1e-12)
    # (iii) ideal, RF band above f0: zero-lag difference-band covariance 0 but S_IQ(f) != 0 (not independent)
    up = _spec(N0, 1000.0, 1300.0)
    q2 = mn.mixer_noise_iq(MULT, IDEAL, CW_S, R_RF, _ncfg(up), frequencies_hz=[50.0, 150.0], bands_hz=[(0.0, 250.0)])
    assert abs(q2.band_covariance_iq_v2[0]) <= 1e-12 * q2.band_variance_i_v2[0]
    assert np.all(np.abs(np.asarray(q2.s_iq_v2_hz)) > 0.1 * g2 * s0)
    # (iv) rho_IQ = -sin(phi_e) for ANY RF spectrum, band and rho (no additive noise): symmetric and asymmetric bands,
    # difference, sum and full bands, multiplier and conversion gain with rho = 0.37
    ph = iq.IQConfig(gain_error=0.04, phase_error_rad=0.21)
    cases = [(sym, [(0.0, 150.0), (1700.0, 2300.0), (0.0, 3000.0)]),
             (_spec(N0, 1010.0, 1300.0), [(0.0, 250.0), (1900.0, 2400.0), (0.0, 3000.0)])]
    for mixer in (MULT, CONVR):
        for sp_, bands in cases:
            q3 = mn.mixer_noise_iq(mixer, ph, CW_S, R_RF, _ncfg(sp_), bands_hz=bands)
            for k in range(len(bands)):
                assert q3.band_variance_i_v2[k] > 0
                assert abs(q3.band_correlation_iq[k] - (-math.sin(0.21))) <= 1e-12


# ============================================================================ T16 imbalance
def test_t16_imbalance_q_power_and_noise_image():
    up = _spec(1e-18, 1000.0, 1300.0)
    f = np.array([-250.0, -100.0, 100.0, 250.0])
    q = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, _ncfg(up), frequencies_hz=f)
    assert np.allclose(q.s_qq_v2_hz, (1 + IMB.gain_error) ** 2 * np.asarray(q.s_ii_v2_hz), rtol=1e-12, atol=0)
    a, b = _ab(IMB)
    s0 = 1e-18 * R_RF
    # RF only above the LO: positive z frequencies carry |a|^2 (direct), negative ones |b|^2 (noise image)
    assert np.allclose(np.asarray(q.s_z_v2_hz)[2:], 4 * 0.25 * abs(a) ** 2 * s0 / 2, rtol=1e-12, atol=0)
    assert np.allclose(np.asarray(q.s_z_v2_hz)[:2], 4 * 0.25 * abs(b) ** 2 * s0 / 2, rtol=1e-12, atol=0)


# ============================================================================ T17 validity
@pytest.mark.parametrize("w", [SAW_S, TRI_S, SFCW_S], ids=["saw", "tri", "sfcw"])
def test_t17_converted_noise_not_evaluated_for_swept_lo(w):
    cfg = _ncfg(_spec(), e2=1e-17, fadd=5000.0)
    r = mn.mixer_noise_real(MULT, w, R_RF, cfg, frequencies_hz=[50.0], bands_hz=[(0.0, 100.0)])
    assert not r.converted_evaluated and r.converted_reason
    assert np.isnan(r.psd_v2_hz[0]) and np.isnan(r.band_variance_v2[0])
    assert np.asarray(r.additive_psd_v2_hz)[0] == 1e-17 and r.band_additive_variance_v2[0] == 1e-17 * 100.0
    q = mn.mixer_noise_iq(MULT, IMB, w, R_RF, cfg, frequencies_hz=[50.0], bands_hz=[(0.0, 100.0)])
    assert not q.converted_evaluated and np.isnan(q.s_ii_v2_hz[0])
    r0 = mn.mixer_noise_real(MULT, w, R_RF, _ncfg(None, e2=1e-17, fadd=5000.0), bands_hz=[(0.0, 100.0)])
    assert r0.band_variance_v2[0] == 1e-17 * 100.0


# ============================================================================ T18 LO phase / delays do not change CW noise
def test_t18_lo_phase_and_delays_do_not_change_noise():
    cfg = _ncfg(_spec(1e-18, 870.0, 1290.0), e2=1e-17, fadd=3000.0)
    f = np.linspace(-2500.0, 2500.0, 101)
    q1 = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, cfg, frequencies_hz=f, bands_hz=[(0.0, 300.0)])
    q2 = mn.mixer_noise_iq(dataclasses.replace(MULT, lo_phase_rad=1.234), IMB, CW_S, R_RF, cfg, frequencies_hz=f,
                           bands_hz=[(0.0, 300.0)])
    for k in ("s_ii_v2_hz", "s_qq_v2_hz", "s_iq_v2_hz", "s_z_v2_hz", "c_z_v2_hz", "band_covariance_iq_v2"):
        assert np.array_equal(np.asarray(getattr(q1, k)), np.asarray(getattr(q2, k))), k
    sig = mn.mixer_noise_iq.__doc__ or ""
    assert "delay" in sig.lower()


# ============================================================================ T19 rho split
def test_t19_rho_split_and_overlap_refusal():
    s = _spec(1e-18, 800.0, 1200.0)
    r1 = mn.mixer_noise_real(CONV, CW_S, R_RF, _ncfg(s), bands_hz=[(0.0, 300.0), (1700.0, 2300.0)])
    r2 = mn.mixer_noise_real(CONVR, CW_S, R_RF, _ncfg(s), bands_hz=[(0.0, 300.0), (1700.0, 2300.0)])
    assert r1.band_variance_v2[0] == r2.band_variance_v2[0]
    assert math.isclose(r2.band_variance_v2[1], 0.37 ** 2 * r1.band_variance_v2[1], rel_tol=1e-12)
    wide = _spec(1e-18, 100.0, 2500.0)                     # |fb - f0| = 1500 > fa + f0 = 1100: images overlap
    bad = mn.mixer_noise_real(CONVR, CW_S, R_RF, _ncfg(wide), bands_hz=[(0.0, 300.0)])
    assert not bad.converted_evaluated and "overlap" in bad.converted_reason and np.isnan(bad.band_variance_v2[0])
    ok = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(wide), bands_hz=[(0.0, 300.0)])
    assert ok.converted_evaluated and np.isfinite(ok.band_variance_v2[0])


# ============================================================================ T20 temperature helpers
def test_t20_dsb_ssb_definitions():
    Td, Gc, R = 580.0, 0.25, 50.0
    e2 = mn.additive_density_from_dsb_temperature(Td, Gc, R)
    assert math.isclose(e2, 2 * K_B * Td * Gc * R, rel_tol=4 * U)
    Fd = mn.dsb_noise_factor(Td)
    assert math.isclose(Fd, 1 + Td / T0, rel_tol=4 * U)
    Fs = mn.ssb_noise_factor_from_dsb(Fd)
    assert math.isclose(Fs, 2 * Fd, rel_tol=4 * U)
    assert math.isclose(10 * math.log10(Fs) - 10 * math.log10(Fd), 10 * math.log10(2), rel_tol=1e-12)


# ============================================================================ T21 RF feedthrough present
def test_t21_rf_feedthrough_present_refuses_overlapping_bands():
    cfg = _ncfg(_spec(1e-18, 800.0, 1200.0), rf_feedthrough_present=True)
    r = mn.mixer_noise_real(MULT, CW_S, R_RF, cfg, bands_hz=[(0.0, 300.0), (700.0, 900.0), (1150.0, 1500.0)])
    v = np.asarray(r.band_variance_v2)
    assert np.isfinite(v[0]) and np.isnan(v[1]) and np.isnan(v[2])
    assert list(np.asarray(r.band_defined)) == [True, False, False]


# ============================================================================ T22 deterministic outputs unchanged
def test_t22_deterministic_outputs_unchanged():
    cfg = T51._cfg(CW_S, [T44.TS(1.0)], ant=T51.ANT_S, c=T51.C_S)
    r4 = s4.simulate(cfg, np.array([0.0103, 0.0217]))
    a1 = mx.mix_real(r4, MULT)
    b1 = iq.mix_iq(r4, MULT, IMB)
    mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec(), e2=1e-17, fadd=4000.0), bands_hz=[(0.0, 100.0)])
    mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, _ncfg(_spec(), e2=1e-17, fadd=4000.0), bands_hz=[(0.0, 100.0)])
    a2 = mx.mix_real(r4, MULT)
    b2 = iq.mix_iq(r4, MULT, IMB)
    for k in ("difference_v", "sum_v", "total_v"):
        assert np.array_equal(np.asarray(getattr(a1, k)), np.asarray(getattr(a2, k)), equal_nan=True), k
    for k in ("i_difference_v", "q_difference_v", "i_total_v", "q_total_v"):
        assert np.array_equal(np.asarray(getattr(b1, k)), np.asarray(getattr(b2, k)), equal_nan=True), k
    names = ["waveform.py", "transmitter.py", "antenna.py", "tx_chain.py", "target.py", "radar_equation.py",
             "moving_target.py", "multi_target.py", "moving_scene.py", "stage3.py", "receiver.py", "rx_chain.py",
             "rx_noise.py", "stage4.py", "__init__.py", "mixer.py", "iq.py", "mixer_delay.py", "mixer_leakage.py"]
    p = subprocess.run(["git", "diff", "--name-only", BASELINE, "--"] + [f"fmcwsim/{n}" for n in names], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "", p.stdout


# ============================================================================ T23 validation, labels
def test_t23_validation_and_labels():
    for kw in ({"density_w_hz": -1.0}, {"f_low_hz": 0.0}, {"f_high_hz": 700.0}, {"density_w_hz": float("nan")},
               {"impedance_ohm": 0.0}):
        base = {"density_w_hz": 1e-18, "f_low_hz": 800.0, "f_high_hz": 1200.0, "impedance_ohm": R_RF}
        base.update(kw)
        with pytest.raises(ValueError):
            mn.RFNoiseSpectrum(**base)
    with pytest.raises(ValueError):
        mn.MixerNoiseConfig(additive_density_v2_hz=1e-18, additive_band_hz=1e3, additive_iq_correlation=1.5)
    with pytest.raises(ValueError):
        mn.MixerNoiseConfig(additive_density_v2_hz=1e-18)                       # no band declared
    with pytest.raises(ValueError):
        mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec()), bands_hz=[(200.0, 100.0)])
    with pytest.raises(ValueError):
        mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec()), frequencies_hz=[-1.0])
    r = mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec()), bands_hz=[(0.0, 100.0)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.band_variance_v2 = None
    assert "SYNTHETIC" in r.label
    names = {f.name for f in dataclasses.fields(r)}
    assert set(r.kinds) <= names and set(r.units) <= names
    assert all(v in ("expected_value", "parameter", "indicator", "coordinate", "bound") for v in r.kinds.values())
    assert "physical_real" not in r.kinds.values()


# ============================================================================ T24 full-scale bound
def _ovF(a, b, c, d):
    v = min(b, d) - max(a, c)
    return v if v > 0 else Fr(0)


def _exact_parts(fa, fb, f0, f1, f2):
    """EXACT (rational) overlap lengths of record (3.6) for float inputs taken at face value (O6)."""
    fa, fb, f0, f1, f2 = (Fr(v) for v in (fa, fb, f0, f1, f2))
    up = _ovF(f0 + f1, f0 + f2, fa, fb)
    lo = _ovF(f0 - min(f2, f0), f0 - min(f1, f0), fa, fb)
    sm = _ovF(max(f1, f0) - f0, max(f2, f0) - f0, fa, fb)
    return up, lo, sm


def _bound_10_1(V, g2, s0, rho, f0, fa, fb, f1, f2):
    """Record (10.1), written here independently."""
    S = f0 + fa + fb + f1 + f2
    return 32 * U * V + 3 * U * S * g2 * s0 * (2 + rho * rho)


def test_t24_full_scale_bound():
    """Record 10.2 (R5.5D-02): the reported absolute bound holds against an EXACT rational oracle at S-band, including
    0.5 Hz bands straddling image edges, and equals (10.1) (so a vacuous bound fails)."""
    r4 = T44._run(T44._cfg4())
    sp = mn.rf_noise_from_stage4(r4)
    cases = [(CONV, CW24, sp, [(0.0, 1e5), (1e5, 3.1e8), (4.7e9, 5.1e9)])]
    rng = np.random.default_rng(55)
    for _ in range(200):
        f0 = float(rng.uniform(2.4e9, 2.5e9))
        fa = f0 + float(rng.uniform(-1.5e8, -5e7))
        fb = fa + float(rng.uniform(1.5e8, 2.5e8))
        edges = [fa + f0, fb + f0, fb - f0, f0 - fa]
        bands = [(e - 0.25, e + 0.25) for e in edges]
        spec = mn.RFNoiseSpectrum(density_w_hz=float(rng.uniform(1e-21, 1e-19)), f_low_hz=fa, f_high_hz=fb,
                                  impedance_ohm=R_RF)
        cases.append((CONVR, wf.CWWaveform(f0), spec, bands))
    for mixer, cw, spec, bands in cases:
        R = spec.impedance_ohm
        r = mn.mixer_noise_real(mixer, cw, R, _ncfg(spec), bands_hz=bands)
        g = r.voltage_conversion
        g2, s0, rho = g * g, spec.density_w_hz * R, _rho(mixer)
        gs = Fr(g) ** 2 * Fr(spec.density_w_hz) * Fr(R)
        for k, (f1, f2) in enumerate(bands):
            up, lo, sm = _exact_parts(spec.f_low_hz, spec.f_high_hz, cw.f0, f1, f2)
            exact = gs * (up + lo + Fr(rho) ** 2 * sm)
            V, bd = r.band_variance_v2[k], r.band_error_bound_v2[k]
            assert abs(Fr(V) - exact) <= Fr(bd), (cw.f0, f1, f2)
            assert math.isclose(bd, _bound_10_1(V, g2, s0, rho, cw.f0, spec.f_low_hz, spec.f_high_hz, f1, f2),
                                rel_tol=1e-12)
    # I/Q at full scale: var_Q and the covariance against the exact oracle and their reported bounds
    q = mn.mixer_noise_iq(CONV, IMB, CW24, r4.output_impedance_ohm, _ncfg(sp), bands_hz=cases[0][3])
    g = q.voltage_conversion
    gs = Fr(g) ** 2 * Fr(sp.density_w_hz) * Fr(sp.impedance_ohm)
    one_eps, s_pe = Fr(1 + IMB.gain_error), Fr(math.sin(IMB.phase_error_rad))
    for k, (f1, f2) in enumerate(cases[0][3]):
        up, lo, sm = _exact_parts(sp.f_low_hz, sp.f_high_hz, CW24.f0, f1, f2)
        Vi = gs * (up + lo + sm)
        assert abs(Fr(q.band_variance_i_v2[k]) - Vi) <= Fr(q.band_error_bound_i_v2[k])
        assert abs(Fr(q.band_variance_q_v2[k]) - one_eps ** 2 * Vi) <= Fr(q.band_error_bound_q_v2[k])
        assert abs(Fr(q.band_covariance_iq_v2[k]) + one_eps * s_pe * Vi) <= Fr(q.band_covariance_error_bound_v2[k])
        assert q.band_error_bound_i_v2[k] <= 64 * U * float(Vi) + 4 * U * 1.7e10 * float(gs) * 3


# ============================================================================ T25 single impedance source (record 10.4)
def test_t25_single_impedance_source_of_truth():
    with pytest.raises(ValueError, match="impedance"):
        mn.mixer_noise_real(MULT, CW_S, R_RF, _ncfg(_spec(r=100.0)), bands_hz=[(0.0, 100.0)])
    with pytest.raises(ValueError, match="impedance"):
        mn.mixer_noise_iq(CONV, IMB, CW_S, R_RF, _ncfg(_spec(r=100.0)), bands_hz=[(0.0, 100.0)])
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mn.mixer_noise_real(MULT, CW_S, bad, _ncfg(), bands_hz=[(0.0, 100.0)])
    # equal impedances: conversion-gain power G_c N_RF, independent of R_RF (record 3.6)
    N0, fa, fb = 1e-18, 800.0, 1200.0
    for R in (100.0, R_RF):
        r = mn.mixer_noise_real(CONV, CW_S, R, _ncfg(_spec(N0, fa, fb, r=R)), bands_hz=[(0.0, 900.0)])
        assert math.isclose(r.band_power_w[0], 10.0 ** (CONV.conversion_gain_db / 10.0) * N0 * (fb - fa), rel_tol=1e-12)


# ============================================================================ T26 Monte-Carlo power addition (record 10.3)
def _mc_branches(mixer, iqc, f0, theta, M=200, seed=2026, fs=8192, k_lo=801, k_hi=1299, s0=1.0):
    """Test-local Gaussian generator (O6): band-limited WSS Gaussian n(t) with i.i.d. complex bin coefficients
    (E|X|^2 = s0/2 per 1 Hz bin on bins k_lo..k_hi, i.e. one-sided density s0 V^2/Hz on [k_lo - 1/2, k_hi + 1/2]),
    T = 1 s, LO on an integer bin so that upper- and lower-sideband images SHARE bins. Yields (X_I, X_Q) per run."""
    rng = np.random.default_rng(seed)
    n = fs
    t = np.arange(n) / fs
    k = np.arange(n // 2 + 1)
    band = (k >= k_lo) & (k <= k_hi)
    lo_i = mixer.k_m_per_v * mixer.lo_amplitude_v * np.cos(2 * math.pi * f0 * t + theta)
    lo_q = (1 + iqc.gain_error) * mixer.k_m_per_v * mixer.lo_amplitude_v * np.cos(
        2 * math.pi * f0 * t + theta + math.pi / 2 + iqc.phase_error_rad)
    for _ in range(M):
        Z = np.zeros(k.size, complex)
        Z[band] = (rng.standard_normal(band.sum()) + 1j * rng.standard_normal(band.sum())) * math.sqrt(s0 / 4)
        x = np.fft.irfft(Z * n, n)
        yield np.fft.rfft(x * lo_i) / n, np.fft.rfft(x * lo_q) / n, k


@pytest.mark.parametrize("theta", [0.3, 1.9])
def test_t26_monte_carlo_sideband_power_addition(theta):
    """Uncorrelated upper/lower sideband components add in POWER (record 10.3, R5.5D-03 problem 4); the LO phase does
    not change the time-averaged statistics (R5.5D-10, T18 made physical). Tolerance: 5 standard errors (pre-registered)."""
    M, s0 = 200, 1.0
    bins = [(1, 200), (200, 300), (1800, 2300)]
    P = np.zeros((M, len(bins)))
    C = np.zeros(M, complex)
    for r, (XI, XQ, k) in enumerate(_mc_branches(MULT, IMB, F0S, theta, M=M, s0=s0)):
        for j, (b1, b2) in enumerate(bins):
            m = (k >= b1) & (k < b2)
            P[r, j] = 2 * np.sum(np.abs(XI[m]) ** 2)
        m = (k >= 1) & (k < 200)
        C[r] = np.sum(XI[m] * np.conj(XQ[m]))
    spec = mn.RFNoiseSpectrum(density_w_hz=s0 / R_RF, f_low_hz=800.5, f_high_hz=1299.5, impedance_ohm=R_RF)
    bands = [(b1 - 0.5, b2 - 0.5) for b1, b2 in bins]
    q = mn.mixer_noise_iq(MULT, IMB, CW_S, R_RF, _ncfg(spec), bands_hz=bands)
    for j in range(len(bins)):
        se = P[:, j].std(ddof=1) / math.sqrt(M)
        assert abs(P[:, j].mean() - q.band_variance_i_v2[j]) <= 5 * se, (j, P[:, j].mean(), q.band_variance_i_v2[j])
    model = complex(q.band_cross_spectrum_iq_v2[0])
    assert abs(C.real.mean() - model.real) <= 5 * C.real.std(ddof=1) / math.sqrt(M)
    assert abs(C.imag.mean() - model.imag) <= 5 * C.imag.std(ddof=1) / math.sqrt(M)


# ============================================================================ T27 O2 cell-wise cross-spectrum (record 10.3)
def test_t27_multisine_cellwise_cross_spectrum():
    """Each 4 Hz IF cell [4m+2, 4m+6) holds one upper- and one lower-sideband image (or one sum image); its value of
    sum X_I conj(X_Q) is phase-independent and equals the integral of S_IQ over the cell (positive frequencies)."""
    fa, fb, N0, f0 = 804.0, 1300.0, 1e-6, 1002.0
    s0, g2 = N0 * R_RF, 0.25
    X, fr = _multisine(fa, fb, s0, f0, MULT, iqc=IMB)
    cells = [(c, c + 4.0) for c in list(np.arange(2.0, 318.0, 4.0)) + list(np.arange(1802.0, 2318.0, 4.0))]
    q = mn.mixer_noise_iq(MULT, IMB, wf.CWWaveform(f0), R_RF, _ncfg(_spec(N0, fa, fb)), bands_hz=cells)
    nz = 0
    for k, (c1, c2) in enumerate(cells):
        m = (fr >= c1) & (fr < c2)
        meas = complex(np.sum(X[0][m] * np.conj(X[1][m])))
        assert abs(complex(q.band_cross_spectrum_iq_v2[k]) - meas) <= 1e-9 * g2 * s0 * 4.0, (c1, meas)
        nz += abs(meas) > 0.1 * g2 * s0
    assert nz > 100


# ============================================================================ T28 additive I/Q values
def test_t28_additive_iq_values():
    """ADDED AFTER IMPLEMENTATION, before the mutation run (record section 11): while writing the mutation script,
    N-M13 (additive I/Q correlation ignored) and N-M20 (two-sided additive density e^2 instead of e^2/2) were found to
    have no pre-registered killer (T13 checks only Hermitian / PSD structure). Values from record 5.1 / 7.2, written
    independently: S_II = e_I^2/2, S_QQ = e_Q^2/2, S_IQ = c e_I e_Q / 2 (|f| <= f_add), S_z = (e_I^2 + e_Q^2)/2,
    C_z = (e_I^2 - e_Q^2)/2 + j c e_I e_Q; band var_I = e_I^2 L, cov = c e_I e_Q L, rho_IQ = c; every waveform."""
    eI2, eQ2, c, fadd = 2e-17, 5e-17, -0.6, 3000.0
    cfg = _ncfg(None, e2=eI2, fadd=fadd, additive_density_q_v2_hz=eQ2, additive_iq_correlation=c)
    f = np.array([-2900.0, -10.0, 0.0, 10.0, 2900.0, 3100.0])
    x = c * math.sqrt(eI2 * eQ2)
    for w in (CW_S, SAW_S, SFCW_S):
        q = mn.mixer_noise_iq(MULT, IMB, w, R_RF, cfg, frequencies_hz=f, bands_hz=[(100.0, 1100.0), (2000.0, 4000.0)])
        sii, sqq, siq = np.asarray(q.s_ii_v2_hz), np.asarray(q.s_qq_v2_hz), np.asarray(q.s_iq_v2_hz)
        assert np.allclose(sii[:5], eI2 / 2, rtol=4 * U, atol=0) and np.allclose(sqq[:5], eQ2 / 2, rtol=4 * U, atol=0)
        assert np.allclose(siq[:5].real, x / 2, rtol=8 * U, atol=0) and np.all(siq[:5].imag == 0)
        assert np.isnan(sii[5]) and np.isnan(sqq[5])
        assert np.allclose(np.asarray(q.s_z_v2_hz)[:5], (eI2 + eQ2) / 2, rtol=4 * U, atol=0)
        assert np.allclose(np.asarray(q.c_z_v2_hz)[:5], (eI2 - eQ2) / 2 + 1j * x, rtol=1e-12, atol=0)
        assert math.isclose(q.band_variance_i_v2[0], eI2 * 1000.0, rel_tol=4 * U)
        assert math.isclose(q.band_variance_q_v2[0], eQ2 * 1000.0, rel_tol=4 * U)
        assert math.isclose(q.band_covariance_iq_v2[0], x * 1000.0, rel_tol=8 * U)
        assert math.isclose(q.band_correlation_iq[0], c, rel_tol=1e-12)
        assert math.isclose(complex(q.band_cross_spectrum_iq_v2[0]).real, x * 500.0, rel_tol=8 * U)
        assert np.isnan(q.band_variance_i_v2[1]) and not q.band_defined[1]
        assert q.proper is False
