"""Stage 2, increment 2.3 — ideal gain-only transmit antenna. SYNTHETIC.

Predictions A1-A10 (written and committed before the first run): docs/reviews/2.3_antenna_validation.md.
A8 and the uniform-beam function were corrected after review 2.3 (A-1, A-2); tests r4/r6 were added then.
Oracles independent of fmcwsim.antenna: the definitions evaluated by hand in this file (plain arithmetic), the
decibel identities, and the Stage 1 / 2.1 objects for the waveform. No propagation, range or pattern is involved.
"""
import math

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)     # EXAMPLE values
A_IN = 0.3


def _gens():
    return [("sawtooth", wf.make_waveform(wf.example_scaled("sawtooth")), ("vco", "reset")),
            ("triangle", wf.make_waveform(wf.example_scaled("triangle")), ("vco", "reset")),
            ("cw", wf.example_cw_scaled(), ("vco",)),
            ("sfcw", wf.example_sfcw_scaled(), ("continuous", "coherent", "reset"))]


def _tx(g=None, cfg=TXC, A=A_IN):
    return tx.Transmitter(wf.example_cw_scaled() if g is None else g, cfg, A_in=A)


def test_a1_isotropic_lossless_limit_is_exact():
    """A1: D = 1 (0 dBi), eta = 1: G_t = 1, P_rad = P_t, EIRP = P_t (bit for bit: 10**0 = 1.0 and 1.0 * x = x),
    P_loss = 0, U_max = P_t / (4 pi)."""
    T = _tx()
    a = an.TransmitAntenna(T)                         # default = lossless isotropic
    assert a.cfg.directivity == 1.0 and a.cfg.gain == 1.0 and a.cfg.gain_dbi == 0.0
    assert a.P_t == T.P_t and a.P_rad == T.P_t and a.eirp == T.P_t and a.P_loss == 0.0
    assert a.U_max == T.P_t / (4 * math.pi)
    assert a.eirp_dbm == tx.watts_to_dbm(T.P_t)


def test_a2_gain_is_efficiency_times_directivity():
    """A2: G_t = eta D; G_t[dBi] = D[dBi] + 10 log10(eta). Linear vs dB forms agree to a few rounding steps
    (rel 8 eps: one pow, one log, one product); dB identity to 1e-12 dB."""
    for d_dbi in (0.0, 3.0, 10.0, 20.0, 44.15):
        for eta in (1.0, 0.8, 0.5, 0.01):
            c = an.AntennaConfig(directivity_dbi=d_dbi, efficiency=eta)
            D = 10 ** (d_dbi / 10)
            assert math.isclose(c.directivity, D, rel_tol=4 * EPS)
            assert math.isclose(c.gain, eta * D, rel_tol=8 * EPS)
            assert abs(c.gain_dbi - (d_dbi + 10 * math.log10(eta))) <= 1e-12
            assert abs(10 * math.log10(c.gain) - c.gain_dbi) <= 1e-12


def test_a3_radiated_power_is_conserved_and_independent_of_directivity():
    """A3: P_rad = eta P_t <= P_t, P_rad + P_loss = P_t (to 2 eps relative), for any D; EIRP > P_t when G_t > 1."""
    T = _tx()
    for eta in (1.0, 0.8, 0.3):
        prs = []
        for d_dbi in (0.0, 10.0, 30.0):
            a = an.TransmitAntenna(T, an.AntennaConfig(d_dbi, eta))
            assert math.isclose(a.P_rad, eta * T.P_t, rel_tol=2 * EPS) and a.P_rad <= T.P_t
            assert math.isclose(a.P_rad + a.P_loss, T.P_t, rel_tol=4 * EPS)
            prs.append(a.P_rad)
            if a.cfg.gain > 1.0:
                assert a.eirp > T.P_t >= a.P_rad
        assert prs[0] == prs[1] == prs[2]            # the directivity does not change the radiated power


def test_a4_eirp_counts_each_gain_exactly_once():
    """A4: EIRP = G_t P_t, P_t at the antenna terminals: EIRP / P_in = G_PA eta D (rel 16 eps: three ratios from
    dB, two products), EIRP[dBm] = P_in[dBm] + G_PA[dB] + G_t[dBi] (1e-12 dB). EXAMPLE anchor computed by hand:
    0.3 V into 50 ohm = 0.9 mW; x 10^1.3 x 0.8 x 100 = 1436.5 mW = 31.573 dBm; P_rad = 14.37 mW."""
    for gpa in (-6.0, 0.0, 13.0, 30.0):
        for d_dbi, eta in ((0.0, 1.0), (20.0, 0.8), (35.0, 0.6)):
            T = _tx(cfg=tx.TxConfig(gain_db=gpa, R_load=75.0), A=0.2)
            a = an.TransmitAntenna(T, an.AntennaConfig(d_dbi, eta))
            ratio = 10 ** (gpa / 10) * eta * 10 ** (d_dbi / 10)
            assert math.isclose(a.eirp / T.P_in, ratio, rel_tol=16 * EPS), (gpa, d_dbi, eta)
            assert abs(a.eirp_dbm - (tx.watts_to_dbm(T.P_in) + gpa + a.cfg.gain_dbi)) <= 1e-12
            # changing G_PA at FIXED terminal power must not change the EIRP: only P_t enters
            T2 = _tx(cfg=tx.TxConfig(gain_db=gpa + 7.0, R_load=75.0), A=0.2 * 10 ** (-7.0 / 20))
            assert math.isclose(T2.P_t, T.P_t, rel_tol=8 * EPS)
            assert math.isclose(an.TransmitAntenna(T2, an.AntennaConfig(d_dbi, eta)).eirp, a.eirp, rel_tol=8 * EPS)
    a = an.TransmitAntenna(_tx(), an.AntennaConfig(20.0, 0.8))
    assert math.isclose(a.eirp, 0.9e-3 * 10 ** 1.3 * 0.8 * 100.0, rel_tol=8 * EPS)
    assert abs(a.eirp_dbm - 31.573) <= 5e-4 and abs(a.P_rad * 1e3 - 14.37) <= 5e-3
    assert math.isclose(a.U_max, a.eirp / (4 * math.pi), rel_tol=2 * EPS)


def test_a5_efficiency_limits():
    """A5: eta -> 1 gives G_t -> D; eta < 1/D gives G_t < 1 (negative dBi)."""
    c = an.AntennaConfig(10.0, 1.0)
    assert c.gain == c.directivity and c.gain_dbi == 10.0
    lossy = an.AntennaConfig(10.0, 0.05)              # eta < 1/D = 0.1
    assert lossy.gain < 1.0 and lossy.gain_dbi < 0.0
    assert an.AntennaConfig(10.0, 0.1).gain == pytest.approx(1.0, rel=4 * EPS)


def test_a6_waveform_frequency_and_phase_are_unchanged():
    """A6: through the ideal gain-only antenna f(t) and phi_TX(t) are bit-identical to the TX output."""
    fs = 40e3
    t = np.arange(-2000, 2000) / fs
    for name, g, models in _gens():
        T = _tx(g)
        a = an.TransmitAntenna(T, an.AntennaConfig(23.0, 0.7))
        assert np.array_equal(a.inst_frequency(t), g.inst_frequency(t)), name
        assert a.t_lim == g.t_lim
        for m in models:
            assert np.array_equal(a.phase(t, model=m, phi0=-1.3), T.phase(t, model=m, phi0=-1.3)), (name, m)
    assert not hasattr(an.TransmitAntenna, "signal")     # no radiated-field or range quantity is modelled


def test_a7_a8_a9_rule_of_thumb_and_uniform_beam():
    """A7 (arithmetic of the prediction, not code): 26,000 deg^2 = 7.92 rad^2 (Richards prints 7.9: 0.25 %).
    A9 (code): 1 deg x 1 deg -> 26,000 = 44.15 dBi; 2.6 deg^2 -> 40 dBi; 2600 deg^2 -> 10 dBi.
    A8, CORRECTED after review 2.3 A-1/A-2. The uniform (top-hat) beam now uses the exact solid angle
    Omega = theta * 2 sin(phi / 2): D = 4 pi / Omega, independent oracle below. The ratio rule of thumb / uniform
    beam is 0.6303 * [2 sin(phi/2) / phi]: it tends to 0.630 (-2.0 dB) for narrow beams and is NOT constant
    (the first version asserted a constant, which was true only by construction of the small-angle formula)."""
    rad2 = 26000.0 * (math.pi / 180.0) ** 2
    assert abs(rad2 - 7.92) <= 5e-3 and abs(rad2 / 7.9 - 1) <= 3e-3
    assert abs(10 * math.log10(an.gain_rule_of_thumb(1.0, 1.0)) - 44.15) <= 5e-3
    assert math.isclose(an.gain_rule_of_thumb(1.3, 2.0), 1e4, rel_tol=4 * EPS)        # 2.6 deg^2 -> 40 dBi
    assert math.isclose(an.gain_rule_of_thumb(52.0, 50.0), 10.0, rel_tol=4 * EPS)     # 2600 deg^2 -> 10 dBi
    assert math.isclose(an.gain_rule_of_thumb(0.5, 3.0), 26000.0 / 1.5, rel_tol=4 * EPS)
    assert math.isclose(an.gain_rule_of_thumb(160.0, 162.5), 1.0, rel_tol=4 * EPS)    # edge of the accepted region
    # uniform beam: exact solid angle, oracle = independent numerical integration of cos(elevation) over the rectangle
    for th_deg, ph_deg in ((1.0, 1.0), (10.0, 2.0), (51.0, 51.0), (120.0, 90.0), (360.0, 180.0)):
        th, ph = math.radians(th_deg), math.radians(ph_deg)
        el = (np.arange(200000) + 0.5) / 200000 * ph - ph / 2          # midpoint rule in elevation
        omega = th * float(np.sum(np.cos(el))) * (ph / 200000)
        assert math.isclose(an.directivity_uniform_beam(th, ph), 4 * math.pi / omega, rel_tol=1e-9), (th_deg, ph_deg)
    assert math.isclose(an.directivity_uniform_beam(2 * math.pi, math.pi), 1.0, rel_tol=2 * EPS)   # whole sphere
    # small-angle error of 4 pi / (theta phi): phi^2 / 24 = 3.30 % to leading order, 3.38 % exactly (0.14 dB) at 51 deg
    ph = math.radians(51.0)
    exact = an.directivity_uniform_beam(ph, ph)
    small = 4 * math.pi / (ph * ph)
    # exact / small = phi / (2 sin(phi/2)) = 1 + phi^2/24 + 7 phi^4/5760 + ...; the next term is 7.6e-4 at 51 deg
    assert abs((exact / small - 1) - ph ** 2 / 24) <= 1e-3 and 0.13 < 10 * math.log10(exact / small) < 0.15
    # ratio rule of thumb / uniform beam: -> 0.6303 for narrow beams, smaller for wide elevation extents
    k = 26000.0 / (4 * math.pi * (180.0 / math.pi) ** 2)
    assert abs(k - 0.6303) <= 5e-5
    for th_deg, ph_deg in ((1.0, 1.0), (0.5, 3.0), (10.0, 2.0), (51.0, 51.0)):
        th, ph = math.radians(th_deg), math.radians(ph_deg)
        r = an.gain_rule_of_thumb(th_deg, ph_deg) / an.directivity_uniform_beam(th, ph)
        assert math.isclose(r, k * 2 * math.sin(ph / 2) / ph, rel_tol=8 * EPS), (th_deg, ph_deg)
    assert abs(an.gain_rule_of_thumb(1, 1) / an.directivity_uniform_beam(math.radians(1), math.radians(1)) - k) < 1e-5
    assert an.gain_rule_of_thumb(51, 51) / an.directivity_uniform_beam(math.radians(51), math.radians(51)) < 0.975 * k


def test_a10_parameter_validation():
    T = _tx()
    for bad in (-0.1, -5e-324, float("nan"), float("inf"), 4000.0):
        with pytest.raises(ValueError):
            an.AntennaConfig(directivity_dbi=bad)
    an.AntennaConfig(directivity_dbi=0.0)
    for bad in (0.0, -0.2, 1.0000001, math.nextafter(1.0, 2.0), float("nan"), float("inf")):
        with pytest.raises(ValueError):
            an.AntennaConfig(efficiency=bad)
    assert an.AntennaConfig(efficiency=1e-9).gain == 1e-9 and an.AntennaConfig(efficiency=1.0).gain == 1.0
    for bad in (True, 1 + 0j, "3", None, np.array([1.0])):
        with pytest.raises(TypeError):
            an.AntennaConfig(directivity_dbi=bad)
        with pytest.raises(TypeError):
            an.AntennaConfig(efficiency=bad)
        with pytest.raises(TypeError):
            an.gain_rule_of_thumb(bad, 1.0)
        with pytest.raises(TypeError):
            an.gain_rule_of_thumb(1.0, bad)
        with pytest.raises(TypeError):
            an.directivity_uniform_beam(0.1, bad)
        with pytest.raises(TypeError):
            an.directivity_uniform_beam(bad, 0.1)
        with pytest.raises(TypeError):
            an.AntennaConfig.from_gain(bad)
    for a, b in ((0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0), (-1.0, -1.0), (200.0, 200.0),
                 (160.0, math.nextafter(162.5, 200.0))):
        with pytest.raises(ValueError):
            an.gain_rule_of_thumb(a, b)
    two_pi = 2 * math.pi
    for a, b in ((0.0, 0.1), (-0.1, 0.1), (0.1, 0.0), (0.1, -0.1), (-0.1, -0.1), (math.nextafter(two_pi, 7.0), 0.1),
                 (0.1, math.nextafter(math.pi, 4.0)), (100.0, 0.01), (4.0, 4.0)):
        with pytest.raises(ValueError):
            an.directivity_uniform_beam(a, b)
    an.directivity_uniform_beam(two_pi, math.pi)
    for bad in (wf.example_cw_scaled(), tx.TxConfig(), None):
        with pytest.raises(TypeError):
            an.TransmitAntenna(bad)
    for bad in (tx.TxConfig(gain_db=20.0), 20.0, {"directivity_dbi": 20.0}):      # review 2.3 A-5
        with pytest.raises(TypeError):
            an.TransmitAntenna(T, bad)
    c = an.AntennaConfig(np.float32(3.0), np.float64(0.5))
    assert type(c.directivity_dbi) is float and c.efficiency == 0.5
    with pytest.raises(TypeError):
        an.TransmitAntenna(T, cfg=None).phase(np.array([0.0, 1j]))      # generator's time rule is inherited


# ---- added in the resolution of review 2.3 (docs/reviews/2.3_skeptic_review.md, A-4, A-6) ---------------------
def test_r4_powers_on_a_full_grid_against_plain_arithmetic():
    """A-4: EIRP, eirp_dbm, P_rad, P_loss and U_max against arithmetic written here from the definitions (no call
    to fmcwsim.antenna on the oracle side), on a grid of D (0 ... 60 dBi), eta (1 ... 1e-6), G_PA (-20 ... 40 dB),
    R_load and A_in. Tolerances: products/ratios of at most six rounded factors (rel 16 eps); dB values 1e-11 dB
    (10 / ln 10 times the relative error, with margin)."""
    for d_dbi in (0.0, 3.0, 20.0, 35.0, 44.15, 60.0):
        for eta in (1.0, 0.8, 0.05, 1e-6):
            for gpa in (-20.0, 0.0, 13.0, 40.0):
                for R, A in ((50.0, 0.3), (75.0, 2.0), (1e3, 1e-2)):
                    T = _tx(cfg=tx.TxConfig(gain_db=gpa, phase_rad=0.3, R_load=R), A=A)
                    a = an.TransmitAntenna(T, an.AntennaConfig(d_dbi, eta))
                    p_in = A * A / (2 * R)
                    p_t = p_in * 10 ** (gpa / 10)
                    D = 10 ** (d_dbi / 10)
                    key = (d_dbi, eta, gpa, R)
                    assert math.isclose(a.P_t, p_t, rel_tol=16 * EPS), key
                    assert math.isclose(a.P_rad, eta * p_t, rel_tol=16 * EPS), key
                    assert math.isclose(a.P_loss, (1 - eta) * p_t, rel_tol=16 * EPS, abs_tol=0.0) or eta == 1.0, key
                    assert math.isclose(a.eirp, eta * D * p_t, rel_tol=16 * EPS), key
                    assert math.isclose(a.U_max, eta * D * p_t / (4 * math.pi), rel_tol=16 * EPS), key
                    dbm = 10 * math.log10(p_in / 1e-3) + gpa + d_dbi + 10 * math.log10(eta)
                    assert abs(a.eirp_dbm - dbm) <= 1e-11, key
                    assert abs(a.cfg.gain_dbi - (d_dbi + 10 * math.log10(eta))) <= 1e-12, key
    # zero input: powers are 0 W; the dBm value is undefined (documented)
    z = an.TransmitAntenna(_tx(A=0.0), an.AntennaConfig(20.0, 0.8))
    assert z.eirp == 0.0 and z.P_rad == 0.0 and z.U_max == 0.0
    with pytest.raises(ValueError):
        z.eirp_dbm


def test_r4_phase_default_path_and_cascaded_tx():
    """A-4 (R2): phase() and inst_frequency() without keywords (the default model) are also bit-identical to the TX
    output, for the four waveforms. EIRP after a cascade of TX stages counts each stage once."""
    t = np.arange(-2000, 2000) / 40e3
    for name, g, _ in _gens():
        T = _tx(g)
        a = an.TransmitAntenna(T, an.AntennaConfig(23.0, 0.7))
        assert np.array_equal(a.phase(t), T.phase(t)), name
        assert np.array_equal(a.phase(t, phi0=0.9), T.phase(t, phi0=0.9)), name
        assert np.array_equal(a.phase(t), g.phase(t) + TXC.phase_rad), name          # theta is still there
        assert np.array_equal(a.inst_frequency(t), T.inst_frequency(t)), name
    st = tx.cascade(tx.TxConfig(gain_db=20.0), tx.TxConfig(gain_db=-6.5), tx.TxConfig(gain_db=3.0))
    a = an.TransmitAntenna(_tx(cfg=st, A=0.3), an.AntennaConfig(10.0, 0.5))
    assert math.isclose(a.eirp, 0.9e-3 * 10 ** 1.65 * 0.5 * 10.0, rel_tol=16 * EPS)


def test_r6_from_gain_sets_directivity_for_an_assumed_efficiency():
    """A-6: a rule-of-thumb GAIN enters the model through from_gain(G_dBi, eta): D[dBi] = G[dBi] - 10 log10(eta), so
    that cfg.gain is the requested gain for any assumed efficiency; refused if it would need D < 1."""
    g_dbi = 10 * math.log10(an.gain_rule_of_thumb(2.0, 30.0))            # fan beam, 26.37 dBi
    for eta in (1.0, 0.8, 0.5):
        c = an.AntennaConfig.from_gain(g_dbi, eta)
        assert abs(c.gain_dbi - g_dbi) <= 1e-12 and c.efficiency == eta
        assert math.isclose(c.gain, 26000.0 / 60.0, rel_tol=16 * EPS)
        assert abs(c.directivity_dbi - (g_dbi - 10 * math.log10(eta))) <= 1e-12
    with pytest.raises(ValueError):
        an.AntennaConfig.from_gain(-3.0, 1.0)             # G < 1 with eta = 1 would need D < 1
    assert an.AntennaConfig.from_gain(-3.0, 0.25).directivity_dbi > 0
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            an.AntennaConfig.from_gain(10.0, bad)
    # re-verification X2: the default efficiency of from_gain is 1 (then D = G)
    d = an.AntennaConfig.from_gain(10.0)
    assert d.efficiency == 1.0 and d.directivity_dbi == 10.0
    # re-verification X9: a rounded dB value of a D = 1 antenna is refused with an explicit message
    with pytest.raises(ValueError, match="would need a directivity"):
        an.AntennaConfig.from_gain(-3.0103, 0.5)


def test_x2_x5_live_transmitter_and_float_extremes():
    """Re-verification X2: the antenna reads its transmitter live (documented): changing the transmitter's input
    amplitude after the antenna was built changes P_t, P_rad and EIRP accordingly. X5: at float extremes the two
    beamwidth helpers raise ValueError (not ZeroDivisionError, and never return inf)."""
    T = _tx()
    a = an.TransmitAntenna(T, an.AntennaConfig(20.0, 0.8))
    e0, r0 = a.eirp, a.P_rad
    T.A_in = 2 * T.A_in
    assert math.isclose(a.eirp, 4 * e0, rel_tol=8 * EPS) and math.isclose(a.P_rad, 4 * r0, rel_tol=8 * EPS)
    assert a.P_t == T.P_t
    for args in ((1e-200, 1e-200), (5e-324, 1.0), (1e-300, 1e-10)):
        with pytest.raises(ValueError):
            an.gain_rule_of_thumb(*args)
    for args in ((5e-324, 1.0), (1e-200, 1e-200), (1.0, 5e-324)):
        with pytest.raises(ValueError):
            an.directivity_uniform_beam(*args)
    assert math.isfinite(an.gain_rule_of_thumb(1e-100, 1e-100)) and math.isfinite(an.directivity_uniform_beam(1e-100, 1e-100))
