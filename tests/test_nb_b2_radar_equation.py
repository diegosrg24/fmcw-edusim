"""Stage 3, increment 3.2 — echo power of a stationary point target (radar range equation up to the radar's
aperture plane). SYNTHETIC.

Predictions A1-A13 (written and committed before the first run): docs/reviews/3.2_echo_power_validation.md.
Oracles independent of fmcwsim.radar_equation: the formulas of Richards eq. (2.3)-(2.8), (1.12) written here from
the RAW inputs (A_in, R_load, G_PA [dB], D [dBi], eta, R, sigma_ref, Gamma), Richards' printed example (2.12),
exact scaling laws, and the 3.1 Echo for the phase. Tolerance for the power quantities: 16 eps relative (each is
a product or quotient of fewer than ten rounded factors; the two 10**(x/10) factors are assumed accurate to
about one eps each). Looser tolerances are stated where a chain of more operations is compared.
"""
import math

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import radar_equation as rq
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
REL = 16 * EPS
FOUR_PI = 4.0 * math.pi
A_IN, R_LOAD, G_PA_DB, D_DBI, ETA = 0.3, 50.0, 13.0, 20.0, 0.8        # EXAMPLE values (NB-B1 chain)
TXC = tx.TxConfig(gain_db=G_PA_DB, phase_rad=0.7, R_load=R_LOAD)
ANT = an.AntennaConfig(D_DBI, ETA)
FS = 40e3
T_GRID = np.arange(-2000, 2000) / FS + 0.37 / FS


def _chain(g=None, txc=TXC, ant=ANT, a_in=A_IN):
    return ch.TransmitChain(wf.example_cw_scaled() if g is None else g, txc, ant, A_in=a_in)


def _eirp_raw(a_in=A_IN, r_load=R_LOAD, g_db=G_PA_DB, d_dbi=D_DBI, eta=ETA):
    """EIRP from the raw inputs, written here: eta 10^(D/10) 10^(G_PA/10) A_in^2 / (2 R_load)."""
    return eta * 10.0 ** (d_dbi / 10.0) * 10.0 ** (g_db / 10.0) * a_in * a_in / (2.0 * r_load)


def _close(a, b, rel=REL):
    return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)


def test_a1_richards_example_eq_2_12():
    """A1: Richards' example (PDF p. 93): P_t = 1 kW, G = 26 000, lambda = 0.03 m, sigma = 100 m^2, R = 10 km ->
    3.07e-9 W as printed (3.0659e-9 W). Intermediate values written here; the chain route (Q_b A_e with
    A_e = lambda^2 G / 4 pi) must agree with the stand-alone formula (2.8)."""
    P_t, G, lam, sigma, R = 1000.0, 26000.0, 0.03, 100.0, 10000.0
    pr = rq.received_power_same_antenna(P_t, G, lam, sigma, R)
    expected = P_t * G ** 2 * lam ** 2 * sigma / (FOUR_PI ** 3 * R ** 4)
    assert _close(pr, expected) and abs(pr - 3.07e-9) < 0.005e-9 and abs(pr - 3.0659e-9) < 0.0001e-9
    # the same through a chain: 1 kW at the antenna terminals (A_in with R_load = 50 ohm, 0 dB amplifier), G = 26 000
    a_in = math.sqrt(2.0 * 50.0 * P_t)
    c = ch.TransmitChain(wf.example_cw_scaled(), tx.TxConfig(0.0, 0.0, 50.0),
                         an.AntennaConfig(10.0 * math.log10(G), 1.0), A_in=a_in)
    r = rq.RadarEquation(c, tg.PointTarget(R), sigma)
    assert _close(r.eirp, P_t * G, 64 * EPS)
    assert abs(r.power_density_at_target - 2.0690e-2) < 0.5e-6
    assert abs(r.backscattered_power - 2.0690) < 0.5e-4
    assert abs(r.power_density_at_radar - 1.6465e-9) < 0.5e-13
    A_e = rq.effective_aperture(G, lam)
    assert abs(A_e - 1.8621) < 0.5e-4
    assert _close(r.received_power(A_e), expected, 128 * EPS)


def test_a2_definitions_from_raw_inputs():
    """A2: Q_t = EIRP / (4 pi R^2), P_b = sigma Q_t, Q_b = P_b / (4 pi R^2), with EIRP from the raw inputs."""
    for R in (0.5, 1.5, 3.0, 150.0, 1.0e4):
        for s_ref in (0.01, 1.0, 37.5):
            r = rq.RadarEquation(_chain(), tg.PointTarget(R), s_ref)
            eirp = _eirp_raw()
            q_t = eirp / (FOUR_PI * R * R)
            assert _close(r.eirp, eirp) and _close(r.power_density_at_target, q_t)
            assert _close(r.backscattered_power, s_ref * q_t)
            assert _close(r.power_density_at_radar, eirp * s_ref / (FOUR_PI ** 2 * R ** 4))
            assert r.range_m == R and r.rcs == s_ref and r.rcs_ref == s_ref
            assert _close(r.wave_amplitude_at_target, math.sqrt(2.0 * q_t))
            assert _close(r.wave_amplitude_at_radar, math.sqrt(2.0 * eirp * s_ref) / (FOUR_PI * R * R))


def test_a3_range_laws():
    """A3: doubling R divides Q_t by 4 (-6.02 dB), Q_b by 16 (-12.04 dB), a_t by 2, a_b by 4; over a decade sweep
    the log-log slopes are -2, -4, -1, -2 (exactly, to rounding: pure power laws)."""
    c = _chain()
    a, b = rq.RadarEquation(c, tg.PointTarget(1.5), 1.0), rq.RadarEquation(c, tg.PointTarget(3.0), 1.0)
    assert _close(a.power_density_at_target / b.power_density_at_target, 4.0)
    assert _close(a.power_density_at_radar / b.power_density_at_radar, 16.0)
    assert _close(a.wave_amplitude_at_target / b.wave_amplitude_at_target, 2.0)
    assert _close(a.wave_amplitude_at_radar / b.wave_amplitude_at_radar, 4.0)
    assert abs(10 * math.log10(b.power_density_at_target / a.power_density_at_target) + 6.0206) < 1e-4
    assert abs(10 * math.log10(b.power_density_at_radar / a.power_density_at_radar) + 12.0412) < 1e-4
    Rs = np.logspace(0, 3, 13)
    objs = [rq.RadarEquation(c, tg.PointTarget(float(R)), 1.0) for R in Rs]
    for attr, slope in (("power_density_at_target", -2.0), ("power_density_at_radar", -4.0),
                        ("wave_amplitude_at_target", -1.0), ("wave_amplitude_at_radar", -2.0)):
        v = np.array([getattr(o, attr) for o in objs])
        s = np.diff(np.log(v)) / np.diff(np.log(Rs))
        assert np.all(np.abs(s - slope) <= 1e-12), (attr, s)


def test_a4_linearity_in_the_transmit_chain_no_double_counting():
    """A4: +3 dB of amplifier gain or of directivity multiplies Q_t, P_b, Q_b by 10^0.3; halving eta halves them;
    doubling A_in multiplies them by 4. The gains are counted once: Q_t equals the raw-input formula (A2), and
    P_t alone (without G_t) or G_t^2 would fail these ratios."""
    tgt = tg.PointTarget(2.0)
    base = rq.RadarEquation(_chain(), tgt, 1.0)
    k = 10.0 ** 0.3
    cases = ((_chain(txc=tx.TxConfig(G_PA_DB + 3.0, 0.7, R_LOAD)), k),
             (_chain(ant=an.AntennaConfig(D_DBI + 3.0, ETA)), k),
             (_chain(ant=an.AntennaConfig(D_DBI, ETA / 2)), 0.5),
             (_chain(a_in=2 * A_IN), 4.0),
             (_chain(txc=tx.TxConfig(G_PA_DB, -2.0, R_LOAD)), 1.0),          # insertion phase: no effect on power
             (_chain(txc=tx.TxConfig(G_PA_DB, 0.7, 2 * R_LOAD)), 0.5))       # same voltage on twice the impedance
    for c, ratio in cases:
        r = rq.RadarEquation(c, tgt, 1.0)
        for attr in ("power_density_at_target", "backscattered_power", "power_density_at_radar"):
            assert _close(getattr(r, attr) / getattr(base, attr), ratio, 64 * EPS), (attr, ratio)
    # an isotropic lossless antenna: Q_t is P_t over the sphere (eq. (2.3))
    iso = rq.RadarEquation(_chain(ant=an.AntennaConfig(0.0, 1.0)), tgt, 1.0)
    p_t = 10.0 ** (G_PA_DB / 10.0) * A_IN * A_IN / (2.0 * R_LOAD)
    assert _close(iso.power_density_at_target, p_t / (FOUR_PI * 4.0))


def test_a5_gamma_and_sigma_are_related_through_the_magnitude_only():
    """A5: sigma = |Gamma|^2 sigma_ref. Gamma = 0.5, 0.5j, -0.5, 0.3-0.4j (|.| = 0.5) give sigma = sigma_ref / 4 and
    the same powers; Gamma = -1 and 1j give sigma = sigma_ref. The powers do not depend on arg(Gamma); the replica
    amplitude |Gamma| A_out of 3.1 is not used (the echo-wave amplitude is sqrt(2 Q_b), not |Gamma| A_out)."""
    c = _chain()
    full = rq.RadarEquation(c, tg.PointTarget(3.0), 8.0)
    for gamma in (0.5, 0.5j, -0.5, complex(0.3, -0.4)):
        r = rq.RadarEquation(c, tg.PointTarget(3.0, gamma), 8.0)
        assert _close(r.rcs, 2.0, 4 * EPS) and r.rcs_ref == 8.0
        assert _close(r.power_density_at_radar, full.power_density_at_radar / 4.0, 8 * EPS)
        assert _close(r.wave_amplitude_at_radar, full.wave_amplitude_at_radar / 2.0, 8 * EPS)
        assert r.power_density_at_target == full.power_density_at_target       # incident density: no target in it
    for gamma in (-1.0, 1j, 1.0):
        assert rq.RadarEquation(c, tg.PointTarget(3.0, gamma), 8.0).power_density_at_radar == full.power_density_at_radar
    assert _close(rq.rcs_from_reflection(8.0, 0.5j), 2.0, 4 * EPS) and rq.rcs_from_reflection(8.0) == 8.0
    assert rq.rcs_from_reflection(8.0, 0.0) == 0.0 and rq.rcs_from_reflection(0.0, 1.0) == 0.0
    assert full.wave_amplitude_at_radar != full.echo.A_replica


def test_a6_no_wavelength_and_no_waveform_dependence():
    """A6: Q_t, P_b, Q_b, a_t, a_b are identical (bitwise) for CW, sawtooth, triangle, SFCW and for a GHz carrier
    with the same amplifier, antenna and A_in."""
    gens = [wf.example_cw_scaled(), wf.make_waveform(wf.example_scaled("sawtooth")),
            wf.make_waveform(wf.example_scaled("triangle")), wf.example_sfcw_scaled(),
            wf.example_cw_lab_like(), wf.make_waveform(wf.example_lab_like())]
    ref = rq.RadarEquation(_chain(gens[0]), tg.PointTarget(1.5, 0.5j), 1.0)
    for g in gens[1:]:
        r = rq.RadarEquation(_chain(g), tg.PointTarget(1.5, 0.5j), 1.0)
        for attr in ("power_density_at_target", "backscattered_power", "power_density_at_radar",
                     "wave_amplitude_at_target", "wave_amplitude_at_radar"):
            assert getattr(r, attr) == getattr(ref, attr), attr


def test_a7_definition_of_sigma_recovered():
    """A7: 4 pi R^2 Q_b / Q_t = sigma and 4 pi R^2 a_b^2 / a_t^2 = sigma (Richards eq. (2.35), (2.36))."""
    for R, s_ref, gamma in ((1.5, 1.0, 1.0), (40.0, 0.02, 0.6j), (2.0e3, 300.0, -0.25)):
        r = rq.RadarEquation(_chain(), tg.PointTarget(R, gamma), s_ref)
        sigma = abs(gamma) ** 2 * s_ref
        assert _close(FOUR_PI * R * R * r.power_density_at_radar / r.power_density_at_target, sigma, 32 * EPS)
        assert _close(FOUR_PI * R * R * (r.wave_amplitude_at_radar / r.wave_amplitude_at_target) ** 2, sigma, 32 * EPS)


def test_a8_echo_wave_amplitude_phase_and_mean_square():
    """A8: w_b(t) = a_b cos(phi_echo(t)), phi_echo from the 3.1 Echo (transmitter phase at t - tau, plus arg Gamma),
    re-formed HERE from the Stage 2 transmitter at instants delayed in the test. For the scaled CW (1 kHz) sampled
    at 40 kHz over 100 whole periods the mean square is Q_b (cos^2 averages to 1/2 exactly on a uniform grid of
    40 samples per period; rounding only: 1e-12 relative) and the peak is a_b. Gamma = -1 inverts the wave.
    The generator's sampling guard applies."""
    R = 0.5 * tg.C0 * 1e-3                                   # tau = 1 ms (EXAMPLE plotting scale of 3.1)
    tau = 2.0 * R / 299_792_458.0
    eirp = _eirp_raw()
    for g, models in ((wf.example_cw_scaled(), ("vco",)), (wf.make_waveform(wf.example_scaled("sawtooth")), ("vco", "reset")),
                      (wf.example_sfcw_scaled(), ("continuous", "coherent", "reset"))):
        c = _chain(g)
        for gamma, arg in ((1.0, 0.0), (0.5j, math.pi / 2), (-0.5j, -math.pi / 2)):
            r = rq.RadarEquation(c, tg.PointTarget(R, gamma), 2.0)
            a_b = math.sqrt(2.0 * eirp * abs(gamma) ** 2 * 2.0) / (FOUR_PI * R * R)
            for m in models:
                ref = c.transmitter.phase(T_GRID - tau, model=m) + arg
                w = r.echo_wave(T_GRID, fs=FS, model=m)
                assert np.all(np.abs(w - a_b * np.cos(ref)) <= a_b * (2 * EPS * (np.abs(ref) + 4.0) + 32 * EPS)), (m, gamma)
    c = _chain()
    r = rq.RadarEquation(c, tg.PointTarget(R), 2.0)
    t = np.arange(0, 4000) / FS                              # 100 periods of 1 kHz
    w = r.echo_wave(t, fs=FS)
    assert _close(float(np.mean(w * w)), r.power_density_at_radar, 1e-12)
    # CORRECTED AFTER THE FIRST RUN (failed prediction, recorded in the validation record 6.1): the first version
    # asserted that the largest SAMPLE equals a_b to 1e-12. The peak of the continuous wave is a_b, but with N = 40
    # samples per period no sample need fall on it: the largest sample lies in [a_b cos(pi / N), a_b] (the sample
    # nearest to a maximum is at most half a sampling interval, i.e. a phase pi / N, away). Obtained: 0.99743 a_b.
    peak = float(np.max(np.abs(w)))
    a_b = r.wave_amplitude_at_radar
    assert a_b * math.cos(math.pi / 40) * (1 - 1e-12) <= peak <= a_b * (1 + 1e-12)
    # TIGHTENED AFTER THE INDEPENDENT REVIEW (R-08): here the phase is known (the 1 ms delay is one whole period
    # of 1 kHz, the insertion phase is 0.7 rad), so the largest sample is a_b max_n |cos(2 pi n / 40 + 0.7)| =
    # 0.99743198 a_b, written here without the module.
    exact = max(abs(math.cos(2.0 * math.pi * n / 40 + 0.7)) for n in range(40))
    assert abs(exact - 0.99743198) < 1e-8 and abs(peak - a_b * exact) <= 1e-12 * a_b
    inv = rq.RadarEquation(c, tg.PointTarget(R, -1.0), 2.0).echo_wave(t, fs=FS)
    assert np.max(np.abs(inv + w)) <= 1e-9 * r.wave_amplitude_at_radar
    with pytest.raises(ValueError):
        r.echo_wave(t, fs=1.9 * 1e3)
    lab = rq.RadarEquation(_chain(wf.example_cw_lab_like()), tg.PointTarget(1.5), 1.0)
    with pytest.raises(ValueError):
        lab.echo_wave(np.arange(1000) / 1e6)                 # a GHz carrier is not sampled at 1 MHz


def test_a9_aperture_relations_and_richards_2_8():
    """A9: P_r = Q_b A_e is linear in A_e; A_e = lambda^2 G / (4 pi) and G = 4 pi A_e / lambda^2 are inverse; with
    A_e = lambda^2 G_t / (4 pi) the chain's P_r equals eq. (2.8) written here with P_t, G_t, lambda, sigma, R."""
    r = rq.RadarEquation(_chain(), tg.PointTarget(1.5, 0.5), 4.0)        # sigma = 1 m^2
    q_b = _eirp_raw() * 1.0 / (FOUR_PI ** 2 * 1.5 ** 4)
    for A in (0.0, 1e-4, 0.01, 2.5):
        assert _close(r.received_power(A), q_b * A) or (A == 0.0 and r.received_power(A) == 0.0)
    for G, lam in ((1.0, 0.1396), (80.0, 0.1396), (26000.0, 0.03)):
        A = rq.effective_aperture(G, lam)
        assert _close(A, lam * lam * G / FOUR_PI) and _close(rq.gain_from_aperture(A, lam), G)
    lam = 299_792_458.0 / 2.1475e9                                       # EXAMPLE carrier
    G_t = ETA * 10.0 ** (D_DBI / 10.0)
    P_t = 10.0 ** (G_PA_DB / 10.0) * A_IN * A_IN / (2.0 * R_LOAD)
    eq28 = P_t * G_t ** 2 * lam ** 2 * 1.0 / (FOUR_PI ** 3 * 1.5 ** 4)
    assert _close(r.received_power(rq.effective_aperture(G_t, lam)), eq28, 64 * EPS)
    assert _close(rq.received_power_same_antenna(P_t, G_t, lam, 1.0, 1.5), eq28, 64 * EPS)
    assert _close(rq.far_field_distance(1.5, 0.03), 150.0) and _close(rq.far_field_distance(1.5, 0.03, factor=1.0), 75.0)


def test_a10_example_numbers_at_laboratory_like_scale():
    """A10 (EXAMPLE values): P_in = 0.9 mW, P_t = 17.957 mW, EIRP = 1.4366 W; R = 1.5 m, sigma = 1 m^2:
    Q_t = 5.081e-2 W/m^2, Q_b = 1.797e-3 W/m^2, Q_b / Q_t = 1 / (9 pi); R = 3 m: 1.270e-2 and 1.123e-4 W/m^2."""
    c = _chain(wf.make_waveform(wf.example_lab_like()))
    b = c.budget()
    assert abs(b.P_in - 0.9e-3) < 1e-9 and abs(b.P_t - 17.957e-3) < 0.5e-6 and abs(b.eirp - 1.4366) < 0.5e-4
    r = rq.RadarEquation(c, tg.PointTarget(1.5), 1.0)
    assert abs(r.power_density_at_target - 5.081e-2) < 0.5e-5 and abs(r.power_density_at_radar - 1.797e-3) < 0.5e-6
    assert _close(r.power_density_at_radar / r.power_density_at_target, 1.0 / (9.0 * math.pi), 8 * EPS)
    r3 = rq.RadarEquation(c, tg.PointTarget(3.0), 1.0)
    assert abs(r3.power_density_at_target - 1.270e-2) < 0.5e-5 and abs(r3.power_density_at_radar - 1.123e-4) < 0.5e-7


def test_a11_domain_and_limiting_cases():
    c = _chain()
    with pytest.raises(ValueError):
        rq.RadarEquation(c, tg.PointTarget(0.0), 1.0)                    # R = 0: singular
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            rq.RadarEquation(c, tg.PointTarget(1.0), bad)
        with pytest.raises(ValueError):
            rq.rcs_from_reflection(bad)
    for bad in (True, "1", None, [1.0], 1 + 0j):
        with pytest.raises(TypeError):
            rq.RadarEquation(c, tg.PointTarget(1.0), bad)
    with pytest.raises(TypeError):
        rq.RadarEquation(c.transmitter, tg.PointTarget(1.0), 1.0)        # no antenna gain without the chain
    with pytest.raises(TypeError):
        rq.RadarEquation(c, 1.5, 1.0)
    with pytest.raises(ValueError):
        rq.rcs_from_reflection(1.0, 1.5)                                  # |Gamma| > 1 (3.1 rule)
    # zero scattering: no echo, incident density unchanged
    for tgt, s_ref in ((tg.PointTarget(2.0, 0.0), 5.0), (tg.PointTarget(2.0), 0.0)):
        r = rq.RadarEquation(c, tgt, s_ref)
        assert r.rcs == 0.0 and r.backscattered_power == 0.0 and r.power_density_at_radar == 0.0
        assert r.wave_amplitude_at_radar == 0.0 and r.received_power(1.0) == 0.0
        assert np.all(r.echo_wave(T_GRID, fs=FS) == 0.0)
        assert r.power_density_at_target > 0.0
    # no transmission
    r0 = rq.RadarEquation(_chain(a_in=0.0), tg.PointTarget(2.0), 1.0)
    assert r0.eirp == 0.0 and r0.power_density_at_target == 0.0 and r0.power_density_at_radar == 0.0
    # aperture
    r = rq.RadarEquation(c, tg.PointTarget(2.0), 1.0)
    for bad in (-1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            r.received_power(bad)
    with pytest.raises(TypeError):
        r.received_power(None)
    for f, args in ((rq.effective_aperture, (1.0, 0.0)), (rq.effective_aperture, (-1.0, 0.1)),
                    (rq.gain_from_aperture, (1.0, -0.1)), (rq.far_field_distance, (0.0, 0.1)),
                    (rq.received_power_same_antenna, (1.0, 1.0, 0.1, 1.0, 0.0)),
                    (rq.received_power_same_antenna, (-1.0, 1.0, 0.1, 1.0, 1.0))):
        with pytest.raises(ValueError):
            f(*args)
    # results that float64 cannot represent are refused, not returned as 0 or inf
    with pytest.raises(ValueError):
        rq.RadarEquation(c, tg.PointTarget(1e-160), 1.0)                 # 4 pi R^2 underflows / Q_t overflows
    with pytest.raises(ValueError):
        rq.RadarEquation(c, tg.PointTarget(1e100), 1.0)                  # Q_b underflows
    with pytest.raises(ValueError):
        rq.RadarEquation(c, tg.PointTarget(1e200), 1.0)                  # 3.1: finite delay, but R^2 overflows
    # ADDED AFTER THE MUTATION SAMPLE (M44): results that OVERFLOW are refused (not returned as inf)
    near = rq.RadarEquation(c, tg.PointTarget(1e-3), 1.0)
    assert near.power_density_at_radar > 1.0
    with pytest.raises(ValueError):
        near.received_power(1e305)
    with pytest.raises(ValueError):
        rq.effective_aperture(1e200, 1e100)
    with pytest.raises(ValueError):
        rq.gain_from_aperture(1e300, 1e-10)
    with pytest.raises(ValueError):
        rq.received_power_same_antenna(1e200, 1e100, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        rq.far_field_distance(1e200, 1e-10)
    # ADDED AFTER THE MUTATION SAMPLE (M49): the propagation speed given to RadarEquation reaches the echo delay
    # (EXAMPLE: sound-like 343 m/s, only as a numerical case; the power quantities do not depend on c)
    slow = rq.RadarEquation(c, tg.PointTarget(2.0), 1.0, c=343.0)
    assert slow.echo.c == 343.0 and slow.echo.tau == 2.0 * 2.0 / 343.0 and r.echo.tau == 2.0 * 2.0 / 299_792_458.0
    assert slow.power_density_at_radar == r.power_density_at_radar
    ref = c.transmitter.phase(T_GRID - 4.0 / 343.0)
    a_b = slow.wave_amplitude_at_radar
    assert np.all(np.abs(slow.echo_wave(T_GRID, fs=FS) - a_b * np.cos(ref)) <= a_b * (2 * EPS * (np.abs(ref) + 4.0) + 32 * EPS))
    # ADDED AFTER THE INDEPENDENT REVIEW (R-04 .. R-09) -------------------------------------------------------
    # R-07: a SUBNORMAL (non-zero) result is refused (Q_b(2 m) = 5.7e-4 W/m^2 times 1e-306 m^2 = 5.7e-310 W)
    with pytest.raises(ValueError):
        r.received_power(1e-306)
    # R-07: zero cases of the stand-alone helpers are legitimate zeros
    assert rq.effective_aperture(0.0, 0.1) == 0.0 and rq.gain_from_aperture(0.0, 0.1) == 0.0
    assert rq.received_power_same_antenna(1.0, 1.0, 0.1, 0.0, 1.0) == 0.0
    assert rq.received_power_same_antenna(0.0, 1.0, 0.1, 1.0, 1.0) == 0.0
    # R-07: the far-field factor is validated
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            rq.far_field_distance(1.0, 0.1, factor=bad)
    with pytest.raises(TypeError):
        rq.far_field_distance(1.0, 0.1, factor=True)
    # R-05: an underflowing denominator is a ValueError, not a ZeroDivisionError
    for f, args in ((rq.gain_from_aperture, (1.0, 1e-170)), (rq.gain_from_aperture, (0.0, 1e-170)),
                    (rq.received_power_same_antenna, (1.0, 1.0, 0.1, 1.0, 1e-170)),
                    (rq.received_power_same_antenna, (0.0, 1.0, 0.1, 1.0, 1e-170))):
        with pytest.raises(ValueError):
            f(*args)
    # R-09: -0.0 is stored and returned as +0.0
    z = rq.RadarEquation(c, tg.PointTarget(2.0), -0.0)
    for v in (z.rcs_ref, z.rcs, z.power_density_at_radar, z.wave_amplitude_at_radar, z.received_power(-0.0),
              r.received_power(-0.0)):
        assert v == 0.0 and math.copysign(1.0, v) == 1.0
    # R-04: no aperture collects more than the chain radiates (P_rad = eta P_t = 14.366 mW; EXAMPLE numbers)
    r15 = rq.RadarEquation(c, tg.PointTarget(1.5), 1.0)
    p_rad = ETA * 10.0 ** (G_PA_DB / 10.0) * A_IN * A_IN / (2.0 * R_LOAD)
    q_b = _eirp_raw() / (FOUR_PI ** 2 * 1.5 ** 4)
    assert _close(r15.received_power(7.0), 7.0 * q_b) and 7.0 * q_b < p_rad < 10.0 * q_b
    with pytest.raises(ValueError):
        r15.received_power(10.0)                                         # 17.97 mW > 14.37 mW
    with pytest.raises(ValueError):
        r15.received_power(1.0001 * p_rad / q_b)
    assert _close(r15.received_power(0.9999 * p_rad / q_b), 0.9999 * p_rad, 64 * EPS)
    # R-06: the chain is read LIVE (documented behaviour, pinned here): doubling A_in after construction gives x4;
    # a NaN amplitude is refused at the next read; the representability check is repeated at every read
    live_chain = _chain()
    live = rq.RadarEquation(live_chain, tg.PointTarget(2.0), 1.0)
    q0 = live.power_density_at_radar
    live_chain.transmitter.A_in = 2 * A_IN
    assert _close(live.power_density_at_radar, 4.0 * q0, 8 * EPS) and _close(live.eirp, 4.0 * _eirp_raw(), 8 * EPS)
    live_chain.transmitter.A_in = float("nan")
    with pytest.raises(ValueError):
        live.power_density_at_radar
    live_chain.transmitter.A_in = A_IN
    assert live.power_density_at_radar == q0
    # R-07: echo-wave guard options. strict=False disables the refusal; for a SWEPT waveform the threshold is
    # 2 f_max (scaled sawtooth: 1 to 5 kHz), not 2 f_min
    saw = rq.RadarEquation(_chain(wf.make_waveform(wf.example_scaled("sawtooth"))), tg.PointTarget(2.0), 1.0)
    t6 = np.arange(600) / 6e3
    with pytest.raises(ValueError):
        saw.echo_wave(t6, fs=6e3)                                        # 2 f_min < fs < 2 f_max
    w6 = saw.echo_wave(t6, fs=6e3, strict=False)
    assert w6.shape == t6.shape and np.all(np.abs(w6) <= saw.wave_amplitude_at_radar)
    assert np.array_equal(w6, saw.wave_amplitude_at_radar * np.cos(saw.chain.transmitter.phase(t6 - 4.0 / 299_792_458.0)))
    assert saw.echo_wave(np.arange(1200) / 12e3, fs=12e3).shape == (1200,)
    # read-only attributes
    for name in ("chain", "target", "rcs_ref", "echo"):
        with pytest.raises(AttributeError):
            setattr(r, name, None)
    assert r.echo.tau == tg.round_trip_delay(2.0) and r.target.range_m == 2.0 and r.chain is c


def test_a12_range_below_which_eq_2_8_exceeds_the_transmitted_power():
    """A12: Richards' example: (2.8) returns P_r > P_t below R_x = [G^2 lambda^2 sigma / (4 pi)^3]^(1/4) = 13.23 m
    (a necessary sign of invalidity only; the far field of a 1.5 m aperture at 3 cm starts at 150 m)."""
    P_t, G, lam, sigma = 1000.0, 26000.0, 0.03, 100.0
    R_x = (G * G * lam * lam * sigma / FOUR_PI ** 3) ** 0.25
    assert abs(R_x - 13.23) < 0.005
    assert rq.received_power_same_antenna(P_t, G, lam, sigma, 0.99 * R_x) > P_t
    assert rq.received_power_same_antenna(P_t, G, lam, sigma, 1.01 * R_x) < P_t
    assert R_x < rq.far_field_distance(1.5, lam)
