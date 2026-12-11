"""Increment 4.3, review resolution tests (docs/reviews/4.3_resolution.md; findings R4.3-01 ... R4.3-07).

Added AFTER the independent review; the pre-registered file tests/test_nb_b3_rx_noise.py is unchanged. Each test names
the finding it resolves. Oracles are Decimal (50 digits) or exact relations; no tolerance of the pre-registered file is
touched. SYNTHETIC.
"""
import math
from decimal import Decimal, getcontext

import numpy as np
import pytest

import test_nb_b3_rx_noise as T43
from fmcwsim import rx_noise as rn

getcontext().prec = 50
D = Decimal
EPS = T43.EPS
U = EPS / 2
d, rel = T43.d, T43.rel


# ----------------------------------------------------------------------------- R4.3-01 Mahafza printed arithmetic
def test_r01_mahafza_printed_value_from_rounded_g3():
    """Mahafza 2022 p. 240 prints F = 1.2589 + (3.9811 - 1)/0.7943 + (10 - 1)/(100 x 0.7943)
    + (3.9811 - 1)/(0.158 x 100 x 0.7943) = 5.3629 and 10 log(5.3628) = 7.294 dB (TEXT READ). With the printed table
    value G3 = 0.1585 the same arithmetic gives 5.36211; with G3 rounded to 0.158 (as printed in the arithmetic line) it
    gives 5.36286 -> 5.3629. The exact cascade is 5.3619706 (pre-registered test T6b)."""
    F1, F2, F3, F4, G1, G2 = D("1.2589"), D("3.9811"), D(10), D("3.9811"), D("0.7943"), D(100)

    def friis(G3):
        return F1 + (F2 - 1) / G1 + (F3 - 1) / (G1 * G2) + (F4 - 1) / (G1 * G2 * G3)

    assert round(friis(D("0.158")), 4) == D("5.3629")                    # printed value reproduced
    assert round(D(10) * friis(D("0.158")).log10(), 3) == D("7.294")
    assert round(friis(D("0.1585")), 5) == D("5.36211")                  # table value: the record's 5.36211
    assert round(D(10) * D("5.3628").log10(), 3) == D("7.294")            # "5.3628" on the dB line: truncation


# ----------------------------------------------------------------------------- R4.3-03 Planck diagnostic never aborts
@pytest.mark.parametrize("f,T,expected", [(1e-300, 290.0, 1.0), (5e-324, 290.0, 1.0), (1.0, 5e-324, 0.0),
                                          (1e300, 1e-300, 0.0), (2.7e9, 1e-6, None)])
def test_r03_planck_helpers_extremes(f, T, expected):
    r = rn.planck_ratio(f, T)
    assert math.isfinite(r) and 0.0 <= r <= 1.0
    psd = rn.thermal_psd_planck(T, f)
    assert math.isfinite(psd) and 0.0 <= psd <= rn.thermal_psd_classical(T)
    if expected is None:                                                   # x = 1.3e5: Decimal value underflows to 0.0
        dv = T43.d_planck_ratio(f, T)
        assert dv < D("1e-300") and r == 0.0
    else:
        assert r == expected
    if expected == 1.0:
        assert psd == rn.thermal_psd_classical(T)                           # classical limit, not 0 by underflow


def test_r03_center_frequency_domain():
    items = tuple(T43._item(s) for s in T43.EX_SPECS)
    with pytest.raises(ValueError):
        rn.NoiseConfig(0.0, 290.0, items, passband_center_hz=1e-300)
    with pytest.raises(ValueError):
        rn.NoiseConfig(0.0, 290.0, items, passband_center_hz=rn.CENTER_MIN_HZ / 2)
    nc = rn.NoiseConfig(0.0, 290.0, items, passband_center_hz=rn.CENTER_MIN_HZ)
    r = rn.rf_snr(T43._cr(), nc)                                           # B_n = 0 at the smallest f_c: no exception
    assert not r.snr_defined and np.all(np.isnan(r.snr_rf_coherent))
    assert r.planck_check["ratio"] == 1.0 or abs(r.planck_check["ratio"] - 1.0) <= 4 * EPS


# ----------------------------------------------------------------------------- R4.3-04 coverage gaps
def test_r04a_upper_band_edge():
    """Echoes at 2.2258 GHz; band centred at 2.0 GHz with B_n = 300 MHz is [1.85, 2.15] GHz: echoes ABOVE the band."""
    r = rn.rf_snr(T43._cr(), T43._noise(B=300e6, fc=2.0e9))
    fe = np.asarray(T43._cr().port.echo_frequency_hz)
    assert np.all(fe > 2.15e9)
    assert bool(np.all(r.signal_outside_band)) and bool(r.snr_out_of_domain[0])
    r2 = rn.rf_snr(T43._cr(), T43._noise(B=600e6, fc=2.0e9))             # [1.7, 2.3] GHz contains them
    assert not np.any(r2.signal_outside_band)


def test_r04b_planck_overflow_branch():
    """x = h f / (k T) ~ 1.3e5 > 700: the x e^{-x} branch; rf_snr must not raise and reports ratio 0."""
    assert rn.planck_ratio(2.7e9, 1e-6) == 0.0
    r = rn.rf_snr(T43._cr(), T43._noise(Ta=1e-6))
    assert r.planck_check["temperature_k"] == 1e-6 and r.planck_check["ratio"] == 0.0
    assert r.planck_check["classical_relative_overestimate"] == math.inf
    x = 701.0                       # branch value against Decimal (ratio ~ 2.6e-302, a normal float; 800 would underflow)
    T = rn.PLANCK_J_S * 1e12 / rn.BOLTZMANN_J_PER_K / x
    assert rel(rn.planck_ratio(1e12, T), T43.d_planck_ratio(1e12, T)) <= D("1e-12")


def test_r04c_planck_temperature_excludes_active_te():
    """An active stage with T_e = 1 K, below T_a = 290 K and every passive T_p = 290 K, must not be selected."""
    specs = (("te", "LNA", 1.0), ("passive", "cable", 290.0), ("passive", "1:4 transformer", 290.0),
             ("passive", "phase stage", 290.0))
    r = rn.rf_snr(T43._cr(), T43._noise(specs=specs))
    assert r.planck_check["temperature_k"] == 290.0
    specs2 = (("nf", "LNA", 2.0), ("passive", "cable", 77.0), ("passive", "1:4 transformer", 290.0),
              ("passive", "phase stage", 290.0))
    r2 = rn.rf_snr(T43._cr(), T43._noise(specs=specs2))                   # a passive T_p IS selected
    assert r2.planck_check["temperature_k"] == 77.0


def test_r04d_nan_echo_frequency_not_flagged():
    """Stated behaviour (CONVENTIONS['band']): an instant with undefined f_echo (t = NaN) is not flagged by the band
    indicator; its SNR is NaN."""
    cr = T43._cr(T43._port(t=np.array([0.0031, float("nan")])))
    for B in (100e6, 600e6):
        r = rn.rf_snr(cr, T43._noise(B=B))
        assert not np.any(r.signal_outside_band[:, 1])
        assert np.isnan(r.snr_rf_coherent[1])
    assert "NaN" in r.conventions["band"]


# ----------------------------------------------------------------------------- R4.3-05 plan P-01 signal plus noise
def test_r05_signal_plus_noise_shares_the_42_convention():
    """Plan P-01: the passband power of signal plus (uncorrelated) noise across R_M is (|v|^2 + E|n_v|^2) / (2 R_M) =
    P_signal,out + N_out with the 4.2 signal convention P = |v|^2 / (2 R); and P_signal,out / N_out = SNR_RF for the
    matched chain. The oracle is Decimal from the 4.2 phasor and the 4.3 envelope mean square."""
    cr = T43._cr()
    r = rn.rf_snr(cr, T43._noise())
    b = r.budget
    R = d(b.output_impedance_ohm)
    v = complex(np.asarray(cr.output_voltage_phasor_v)[0])
    v2 = d(v.real) ** 2 + d(v.imag) ** 2
    lhs = (v2 + d(b.output_envelope_mean_square_v2)) / (2 * R)
    rhs = d(np.asarray(cr.output_power_w)[0]) + d(b.output_noise_power_w)
    assert abs(lhs / rhs - 1) <= 16 * EPS
    assert abs(v2 / (2 * R) / d(np.asarray(cr.output_power_w)[0]) - 1) <= 8 * EPS     # 4.2 convention, peak phasor
    snr_out = d(np.asarray(cr.output_power_w)[0]) / d(b.output_noise_power_w)
    e = d(r.snr_rf_coherent_error_bound[0])
    assert abs(snr_out - d(r.snr_rf_coherent[0])) <= e + 64 * d(U) * d(r.snr_rf_coherent[0])
    # a power-normalized noise envelope (E|n_v|^2 = R N) would break the sum by N_out / 2
    wrong = (v2 + d(b.output_envelope_mean_square_v2) / 2) / (2 * R)
    assert abs(wrong - rhs) > d(b.output_noise_power_w) / 4


# ----------------------------------------------------------------------------- R4.3-06 coherent vs incoherent
def test_r06_coherent_power_beats_and_averages_to_incoherent():
    """Two echoes with different instantaneous frequencies: P_coh(t) beats at |f1 - f2|; its mean over one whole beat
    period (dense uniform grid inside one chirp) equals the incoherent sum within the beat-sampling error."""
    p0 = T43._port()
    fe = np.asarray(p0.echo_frequency_hz)[:, 0]
    fb = abs(fe[0] - fe[1])
    assert 300.0 < fb < 350.0                                               # 324.6 Hz (review R4.3-06)
    t = 0.0031 + np.arange(64) / 64 / fb                                    # one beat period, 3.08 ms
    p = T43._port(t=t)
    Pc = np.asarray(p.coherent_available_power_w)
    Pi = np.asarray(p.incoherent_available_power_w)
    ok = np.isfinite(Pc) & np.isfinite(Pi)
    assert ok.all()
    assert Pc.max() > 1.5 * Pi.mean() and Pc.min() < 0.5 * Pi.mean()      # a real beat, not a constant offset
    assert abs(Pc.mean() / Pi.mean() - 1) <= 0.05                           # amplitudes drift slowly over 3 ms
    assert "beat" in rn.CONVENTIONS["snr"]
